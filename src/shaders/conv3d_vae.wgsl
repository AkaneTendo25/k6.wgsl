// NTCHW input/output, PyTorch OITHW weights. Clamp in the expanded
// grid before mapping back to the source of nearest-neighbor upsampling.
@compute @workgroup_size(64)
fn conv(@builtin(global_invocation_id) id: vec3u) {
  let i=p[0]+id.x;
  if (i>=p[1]) { return; }
  let C=p[2]; let H=p[3]; let W=p[4]; let O=p[5];
  let OH=p[6]; let OW=p[7]; let K=p[8];
  let dt=p[9]; let ds=p[10]; let ut=p[11]; let us=p[12];
  let oc=i/OW/OH%O;
  let time=i/OW/OH/O*dt;
  let row=i/OW%OH*ds;
  let col=i%OW*ds;
  var sum=f32(b[oc]);
  for (var c=0u;c<C;c++) {
    for (var z=0u;z<K;z++) {
      let t=(max(time+z,K-1)-(K-1)+ut-1)/ut;
      for (var r=0u;r<K;r++) {
        let h=(clamp(row+r,K/2,H*us-1+K/2)-K/2)/us;
        for (var s=0u;s<K;s++) {
          let j=(clamp(col+s,K/2,W*us-1+K/2)-K/2)/us;
          let a=x[((t*C+c)*H+h)*W+j];
          sum+=f32(a)*f32(w[(((oc*C+c)*K+z)*K+r)*K+s]);
        }
      }
    }
  }
  if (p[13]!=0u) { sum+=f32(skip[i]); }
  y[i]=Scalar(sum);
}

// Final 3x3x3 projection. Share a strip of six input pixels between
// four adjacent outputs and all three colors. Preserve OITHW sum order.
@compute @workgroup_size(64)
fn rgb(@builtin(global_invocation_id) id:vec3u) {
  let i=p[0]+id.x;
  if(i>=p[1]){return;}
  let C=p[2]; let H=p[3]; let W=p[4];
  let plane=H*W;
  let time=i*4/plane;
  let pixel=i*4%plane;
  let col=pixel%W;
  let row=pixel/W;
  var red=vec4f(f32(b[0]));
  var green=vec4f(f32(b[1]));
  var blue=vec4f(f32(b[2]));
  for(var c=0u;c<C;c++){
    for(var z=0u;z<3;z++){
      let t=max(time+z,2u)-2;
      for(var r=0u;r<3;r++){
        let h=clamp(row+r,1u,H)-1;
        let src=((t*C+c)*H+h)*W;
        let mid=vec4f(f32(x[src+col]),f32(x[src+col+1]),f32(x[src+col+2]),f32(x[src+col+3]));
        let left=vec4f(f32(x[src+max(col,1u)-1]),mid.xyz);
        let right=vec4f(mid.yzw,f32(x[src+min(col+4,W-1)]));
        let j=c*27+z*9+r*3;
        for(var s=0u;s<3;s++){
          let a=select(select(left,mid,s==1),right,s==2);
          red+=a*f32(w[j+s]);
          green+=a*f32(w[j+s+C*27]);
          blue+=a*f32(w[j+s+C*54]);
        }
      }
    }
  }
  let dst=time*3*plane+pixel;
  for(var j=0u;j<4;j++){
    y[dst+j]=Scalar(red[j]);
    y[dst+j+plane]=Scalar(green[j]);
    y[dst+j+plane*2]=Scalar(blue[j]);
  }
}

var<workgroup> partial: array<f32,64>;
fn reduce(lane:u32, value:f32) -> f32 {
  partial[lane]=value;
  workgroupBarrier();
  for (var d=32u;d>0u;d/=2u) {
    if (lane<d) { partial[lane]+=partial[lane+d]; }
    workgroupBarrier();
  }
  let result=partial[0];
  workgroupBarrier();
  return result;
}

fn offset(i:u32,group:u32,span:u32,frame:u32) -> u32 {
  return i/span*frame+group*span+i%span;
}

// One workgroup per group, reducing over both time and space.
@compute @workgroup_size(64)
fn norm(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32) {
  let group=gid.x+p[0]/64;
  let plane=p[2]; let frame=plane*p[3]; let span=frame/p[4]; let n=span*p[5];
  var sum=0.0;
  for (var i=lane;i<n;i+=64) { sum+=f32(x[offset(i,group,span,frame)]); }
  let mean=reduce(lane,sum)/f32(n);
  var variance=0.0;
  for (var i=lane;i<n;i+=64) {
    let v=f32(x[offset(i,group,span,frame)])-mean;
    variance+=v*v;
  }
  let inv=inverseSqrt(reduce(lane,variance)/f32(n)+1e-6);
  for (var i=lane;i<n;i+=64) {
    let j=offset(i,group,span,frame);
    let c=j%frame/plane;
    let v=(f32(x[j])-mean)*inv*f32(w[c])+f32(b[c]);
    y[j]=Scalar(select(v,v/(1.0+exp(-v)),p[6]!=0u));
  }
}

fn token(i:u32,c:u32) -> u32 {
  return (i/p[2]*p[3]+c)*p[2]+i%p[2];
}

@compute @workgroup_size(64)
fn dotProduct(@builtin(global_invocation_id) id:vec3u) {
  let i=p[0]+id.x;
  if (i>=p[1]) { return; }
  let q=i/p[4]+p[5]; let k=i%p[4];
  if (k/p[2]>q/p[2]) { return; }
  var sum=0.0;
  for (var c=0u;c<p[3];c++) { sum+=f32(x[token(q,c)])*f32(w[token(k,c)]); }
  scores[i]=sum*inverseSqrt(f32(p[3]));
}

@compute @workgroup_size(64)
fn softmax(@builtin(global_invocation_id) id:vec3u) {
  let q=p[0]+id.x;
  if (q>=p[1]) { return; }
  let start=q*p[4]; let end=start+((q+p[5])/p[2]+1)*p[2];
  var peak=scores[start];
  for (var i=start+1;i<end;i++) { peak=max(peak,scores[i]); }
  var sum=0.0;
  for (var i=start;i<end;i++) {
    scores[i]=exp(scores[i]-peak);
    sum+=scores[i];
  }
  for (var i=start;i<end;i++) { scores[i]/=sum; }
}

@compute @workgroup_size(64)
fn attend(@builtin(global_invocation_id) id:vec3u) {
  let i=p[0]+id.x;
  if (i>=p[1]) { return; }
  let q=i/p[3]; let c=i%p[3];
  var v=0.0;
  for (var j=0u;j<((q+p[5])/p[2]+1)*p[2];j++) {
    v+=scores[q*p[4]+j]*f32(x[token(j,c)]);
  }
  y[token(q+p[5],c)]=Scalar(v);
}

// Two 128 x DEPTH panels with a padding vector per row. Each thread owns
// 8 channels x 8 pixels. The two halves of each axis are 64 apart.
@group(0) @binding(1) var<storage,read> filters:array<vec4<Scalar>>;
@group(0) @binding(3) var<storage,read> residual:array<vec4<Scalar>>;
@group(0) @binding(4) var<storage,read_write> output:array<vec4<Scalar>>;
var<workgroup> A:array<vec4f,33*DEPTH>;
var<workgroup> B:array<vec4f,33*DEPTH>;

@compute @workgroup_size(256)
fn gemm(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32) {
  let C=p[2]; let H=p[3]; let W=p[4]; let O=p[5];
  let OH=p[6]; let OW=p[7]; let K=p[8];
  let dt=p[9]; let ds=p[10]; let ut=p[11]; let us=p[12];
  let plane=OH*OW;
  let blocks=(plane+127)/128;
  let group=gid.x+p[0]/64;
  let m=group%blocks*128;
  let n=group/blocks%(O/128)*128;
  let time=group/blocks/(O/128);
  let u=lane%16;
  let v=lane/16;
  let j=lane%32*4;
  let l=lane/32;
  let pixel=m+j;
  let row=pixel/OW*ds;
  let col=pixel%OW*ds;
  var lo:array<vec4f,8>;
  var hi:array<vec4f,8>;
  for(var tap=0u;tap<K*K*K;tap++){
    var pos=time*C*H*W+pixel;
    var dx=vec4u(0,1,2,3);
    if(K==3){
      let t=(max(time*dt+tap/9,2u)-2+ut-1)/ut;
      let h=(clamp(row+tap/3%3,1u,H*us)-1)/us;
      pos=(t*C*H+h)*W;
      dx=(clamp(vec4u(col+tap%3)+dx*ds,vec4u(1),vec4u(W*us))-1)/us;
    }
    for(var base=0u;base<C;base+=DEPTH){
      for(var d=0u;d<DEPTH;d+=8){
        let c=base+l+d;
        let src=pos+c*H*W;
        let f=(tap*C+c)*O+n+j;
        let r=(l+d)*33+j/4;
        var a=vec4f(0);
        if(pixel<plane){
          a=vec4f(f32(x[src+dx.x]),f32(x[src+dx.y]),f32(x[src+dx.z]),f32(x[src+dx.w]));
        }
        A[r]=a;
        B[r]=vec4f(filters[f/4]);
      }
      workgroupBarrier();
      for(var k=0u;k<DEPTH;k+=4){
        {
          let row=(k+0)*33;
          let a0=A[row+u];let a1=A[row+u+16];
          let b0=B[row+v];let b1=B[row+v+16];
          lo[0]=fma(vec4f(b0[0]),a0,lo[0]);
          hi[0]=fma(vec4f(b0[0]),a1,hi[0]);
          lo[1]=fma(vec4f(b0[1]),a0,lo[1]);
          hi[1]=fma(vec4f(b0[1]),a1,hi[1]);
          lo[2]=fma(vec4f(b0[2]),a0,lo[2]);
          hi[2]=fma(vec4f(b0[2]),a1,hi[2]);
          lo[3]=fma(vec4f(b0[3]),a0,lo[3]);
          hi[3]=fma(vec4f(b0[3]),a1,hi[3]);
          lo[4]=fma(vec4f(b1[0]),a0,lo[4]);
          hi[4]=fma(vec4f(b1[0]),a1,hi[4]);
          lo[5]=fma(vec4f(b1[1]),a0,lo[5]);
          hi[5]=fma(vec4f(b1[1]),a1,hi[5]);
          lo[6]=fma(vec4f(b1[2]),a0,lo[6]);
          hi[6]=fma(vec4f(b1[2]),a1,hi[6]);
          lo[7]=fma(vec4f(b1[3]),a0,lo[7]);
          hi[7]=fma(vec4f(b1[3]),a1,hi[7]);
        }
        {
          let row=(k+1)*33;
          let a0=A[row+u];let a1=A[row+u+16];
          let b0=B[row+v];let b1=B[row+v+16];
          lo[0]=fma(vec4f(b0[0]),a0,lo[0]);
          hi[0]=fma(vec4f(b0[0]),a1,hi[0]);
          lo[1]=fma(vec4f(b0[1]),a0,lo[1]);
          hi[1]=fma(vec4f(b0[1]),a1,hi[1]);
          lo[2]=fma(vec4f(b0[2]),a0,lo[2]);
          hi[2]=fma(vec4f(b0[2]),a1,hi[2]);
          lo[3]=fma(vec4f(b0[3]),a0,lo[3]);
          hi[3]=fma(vec4f(b0[3]),a1,hi[3]);
          lo[4]=fma(vec4f(b1[0]),a0,lo[4]);
          hi[4]=fma(vec4f(b1[0]),a1,hi[4]);
          lo[5]=fma(vec4f(b1[1]),a0,lo[5]);
          hi[5]=fma(vec4f(b1[1]),a1,hi[5]);
          lo[6]=fma(vec4f(b1[2]),a0,lo[6]);
          hi[6]=fma(vec4f(b1[2]),a1,hi[6]);
          lo[7]=fma(vec4f(b1[3]),a0,lo[7]);
          hi[7]=fma(vec4f(b1[3]),a1,hi[7]);
        }
        {
          let row=(k+2)*33;
          let a0=A[row+u];let a1=A[row+u+16];
          let b0=B[row+v];let b1=B[row+v+16];
          lo[0]=fma(vec4f(b0[0]),a0,lo[0]);
          hi[0]=fma(vec4f(b0[0]),a1,hi[0]);
          lo[1]=fma(vec4f(b0[1]),a0,lo[1]);
          hi[1]=fma(vec4f(b0[1]),a1,hi[1]);
          lo[2]=fma(vec4f(b0[2]),a0,lo[2]);
          hi[2]=fma(vec4f(b0[2]),a1,hi[2]);
          lo[3]=fma(vec4f(b0[3]),a0,lo[3]);
          hi[3]=fma(vec4f(b0[3]),a1,hi[3]);
          lo[4]=fma(vec4f(b1[0]),a0,lo[4]);
          hi[4]=fma(vec4f(b1[0]),a1,hi[4]);
          lo[5]=fma(vec4f(b1[1]),a0,lo[5]);
          hi[5]=fma(vec4f(b1[1]),a1,hi[5]);
          lo[6]=fma(vec4f(b1[2]),a0,lo[6]);
          hi[6]=fma(vec4f(b1[2]),a1,hi[6]);
          lo[7]=fma(vec4f(b1[3]),a0,lo[7]);
          hi[7]=fma(vec4f(b1[3]),a1,hi[7]);
        }
        {
          let row=(k+3)*33;
          let a0=A[row+u];let a1=A[row+u+16];
          let b0=B[row+v];let b1=B[row+v+16];
          lo[0]=fma(vec4f(b0[0]),a0,lo[0]);
          hi[0]=fma(vec4f(b0[0]),a1,hi[0]);
          lo[1]=fma(vec4f(b0[1]),a0,lo[1]);
          hi[1]=fma(vec4f(b0[1]),a1,hi[1]);
          lo[2]=fma(vec4f(b0[2]),a0,lo[2]);
          hi[2]=fma(vec4f(b0[2]),a1,hi[2]);
          lo[3]=fma(vec4f(b0[3]),a0,lo[3]);
          hi[3]=fma(vec4f(b0[3]),a1,hi[3]);
          lo[4]=fma(vec4f(b1[0]),a0,lo[4]);
          hi[4]=fma(vec4f(b1[0]),a1,hi[4]);
          lo[5]=fma(vec4f(b1[1]),a0,lo[5]);
          hi[5]=fma(vec4f(b1[1]),a1,hi[5]);
          lo[6]=fma(vec4f(b1[2]),a0,lo[6]);
          hi[6]=fma(vec4f(b1[2]),a1,hi[6]);
          lo[7]=fma(vec4f(b1[3]),a0,lo[7]);
          hi[7]=fma(vec4f(b1[3]),a1,hi[7]);
        }
      }
      workgroupBarrier();
    }
  }
  for(var r=0u;r<8;r++){
    let oc=n+v*4+r%4+r/4*64;
    for(var d=0u;d<2;d++){
      let i=m+u*4+d*64;
      if(i<plane){
        let dst=(time*O+oc)*plane+i;
        var val=select(lo[r],hi[r],d==1)+f32(b[oc]);
        if(p[13]!=0){
          val+=vec4f(residual[dst/4]);
        }
        output[dst/4]=vec4<Scalar>(val);
      }
    }
  }
}

@compute @workgroup_size(64)
fn moments(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32) {
  let chunk=gid.x+p[0]/64;
  let group=chunk/p[7];
  let frame=p[2]*p[3]; let span=frame/p[4];
  let start=chunk%p[7]*4096;
  var mean=0.0;
  if(p[8]!=0){mean=scores[p[4]*p[7]+group*2];}
  var sum=0.0;
  for(var i=start+lane;i<min(start+4096,span*p[5]);i+=64){
    let a=f32(x[offset(i,group,span,frame)])-mean;
    sum+=select(a,a*a,p[8]!=0);
  }
  let s=reduce(lane,sum);
  if(lane==0){scores[chunk]=s;}
}

@compute @workgroup_size(64)
fn stats(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32) {
  let group=gid.x+p[0]/64;
  var sum=0.0;
  for(var i=lane;i<p[7];i+=64){sum+=scores[group*p[7]+i];}
  let n=f32(p[2]*p[3]/p[4]*p[5]);
  let value=reduce(lane,sum)/n;
  if(lane==0){
    let j=p[4]*p[7]+group*2;
    if(p[8]==0){scores[j]=value;}
    else{scores[j+1]=inverseSqrt(value+1e-6);}
  }
}

@compute @workgroup_size(64)
fn normalize(@builtin(global_invocation_id) id:vec3u) {
  let i=p[0]+id.x;
  if(i>=p[1]){return;}
  let c=i/p[2]%p[3];
  let j=p[4]*p[7]+c/(p[3]/p[4])*2;
  let v=(f32(x[i])-scores[j])*scores[j+1]*f32(w[c])+f32(b[c]);
  y[i]=Scalar(select(v,v/(1.0+exp(-v)),p[6]!=0));
}

// Frame-aligned tiles permit whole-block causal masking. Each query
// chunk uses local score rows and absolute token indices for Q and Y.
var<workgroup> lhs:array<f32,256>;
var<workgroup> rhs:array<f32,256>;

fn attentionTile(group:u32,lane:u32,project:bool) {
  let cols=select(p[4],p[3],project);
  let row=group/(cols/16)*16;
  let col=group%(cols/16)*16;
  let q=row+p[5];
  let end=(q/p[2]+1)*p[2];
  if(!project && col>=end){return;}
  let u=lane%16;
  let v=lane/16;
  var sum=0.0;
  for(var k=0u;k<select(p[3],end,project);k+=16){
    if(project){
      lhs[u*16+v]=scores[(row+v)*p[4]+k+u];
      rhs[u*16+v]=f32(x[token(k+u,col+v)]);
    }else{
      lhs[lane]=f32(x[token(q+u,k+v)]);
      rhs[lane]=f32(w[token(col+u,k+v)]);
    }
    workgroupBarrier();
    for(var r=0u;r<16;r++){sum+=lhs[r*16+v]*rhs[r*16+u];}
    workgroupBarrier();
  }
  if(project){y[token(q+v,col+u)]=Scalar(sum);}
  else{scores[(row+v)*cols+col+u]=sum*inverseSqrt(f32(p[3]));}
}

@compute @workgroup_size(256)
fn qk(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32) {
  attentionTile(gid.x+p[0]/64,lane,false);
}

@compute @workgroup_size(256)
fn pv(@builtin(workgroup_id) gid:vec3u,@builtin(local_invocation_index) lane:u32) {
  attentionTile(gid.x+p[0]/64,lane,true);
}
