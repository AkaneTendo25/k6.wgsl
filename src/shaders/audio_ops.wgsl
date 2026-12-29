// Bindings and absolute dispatch bounds p[0:2] supplied by VideoGPU.
// Channel-major [C,T]. p[2:8] = T, Cin, Cout, kernel, dilation, transpose stride.
@compute @workgroup_size(64)
fn conv(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x+p[0];
  if (i>=p[1]) { return; }
  let n=p[2]; let ic=p[3]; let oc=p[4]; let k=p[5]; let d=p[6]; let s=p[7];
  let width=n*s;
  let c=i/width;
  let t=i%width;
  var sum=0.0;
  if (p[8]!=0u) { sum=f32(b[c]); }
  if (s==1u) {
    for (var j=0u;j<ic;j++) {
      for (var a=0u;a<k;a++) {
        let q=t+a*d-(k/2u)*d;
        if (q<n) { sum+=f32(x[j*n+q])*f32(w[(c*ic+j)*k+a]); }
      }
    }
  } else {
    let pos=t+(k-s)/2u;
    for (var j=0u;j<ic;j++) {
      for (var a=pos%s;a<k;a+=s) {
        if (a<=pos && (pos-a)/s<n) {
          sum+=f32(x[j*n+(pos-a)/s])*f32(w[(j*oc+c)*k+a]);
        }
      }
    }
  }
  y[i]=Scalar(sum);
}

// Each lane accumulates four adjacent frames for two groups of four channels.
// Split transpose convolution by phase and retain (channel,tap) reduction order.
var<workgroup> samples:array<vec4f,128>;
var<workgroup> taps:array<vec4f,64>;
@compute @workgroup_size(64)
fn convTile(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
  let n=p[2]; let ic=p[3]; let oc=p[4]; let k=p[5]; let d=p[6]; let s=p[7];
  let tile=group.x+p[0]/64u;
  let frames=(n+63u)/64u;
  let start=tile%frames*64u;
  let phase=tile/frames%s;
  let first=tile/frames/s*32u;
  let pos=phase+(k-s)/2u;
  let depth=k/s;
  let row=lane/16u;
  let col=lane%16u;
  var acc:array<vec4f,8>;
  for(var i=0u;i<8u;i++){
    let c=first+row*4u+i%4u+i/4u*16u;
    if(p[8]!=0u && c<oc){acc[i]=vec4f(f32(b[c]));}
  }
  for(var base=0u;base<ic*depth;base+=8u){
    for(var r=row;r<8u;r+=4u){
      let j=(base+r)/depth;
      let a=(base+r)%depth;
      let t=start+col*4u+select(pos/s-a,(a-k/2u)*d,s==1u);
      var v=vec4f(0);
      for(var i=0u;i<4u;i++){
        if(j<ic && t+i<n){v[i]=f32(x[j*n+t+i]);}
      }
      samples[r*16u+col]=v;
    }
    let r=lane/8u;
    let j=(base+r)/depth;
    let a=(base+r)%depth;
    var wv=vec4f(0);
    for(var i=0u;i<4u;i++){
      let c=first+lane%8u*4u+i;
      if(j<ic && c<oc){
        if(s==1u){wv[i]=f32(w[c*ic*k+base+r]);}
        else{wv[i]=f32(w[(j*oc+c)*k+pos%s+a*s]);}
      }
    }
    taps[lane]=wv;
    workgroupBarrier();
    for(var z=0u;z<8u;z++){
      let v=samples[z*16u+col];
      for(var i=0u;i<8u;i++){acc[i]+=v*taps[z*8u+row+i/4u*4u][i%4u];}
    }
    workgroupBarrier();
  }
  for(var i=0u;i<8u;i++){
    let c=first+row*4u+i%4u+i/4u*16u;
    for(var j=0u;j<4u;j++){
      let t=start+col*4u+j;
      if(c<oc && t<n){y[(c*n+t)*s+phase]=Scalar(acc[i][j]);}
    }
  }
}

// A lane owns one frame and one component (1 for pixel norm, 3 for QKV).
@compute @workgroup_size(64)
fn normalizeChannels(@builtin(global_invocation_id) id: vec3u) {
  let i=id.x+p[0];
  if (i>=p[1]) { return; }
  let step=p[2]*p[4];
  let first=(i/step)*p[3]*step+i%step;
  var sum=0.0;
  for (var c=0u;c<p[3];c++) {
    let v=f32(x[first+c*step]);
    sum+=v*v;
  }
  let scale=1.0/(0.0001+sqrt(sum/f32(p[3])));
  for (var c=0u;c<p[3];c++) { y[first+c*step]=Scalar(f32(x[first+c*step])*scale); }
}

@compute @workgroup_size(64)
fn logits(@builtin(global_invocation_id) id: vec3u) {
  let i=id.x+p[0];
  if (i>=p[1]) { return; }
  let n=p[2];
  var sum=0.0;
  for (var c=0u;c<p[3];c++) {
    let base=((i/n/n)*p[3]+c)*3u*n;
    sum+=f32(x[base+(i/n)%n])*f32(x[base+n+i%n]);
  }
  scores[i]=sum*inverseSqrt(f32(p[3]));
}

@compute @workgroup_size(64)
fn softmax(@builtin(global_invocation_id) id: vec3u) {
  let t=id.x+p[0];
  if (t>=p[1]) { return; }
  let n=p[2]; let start=t*n;
  var peak=scores[start];
  for (var j=1u;j<n;j++) { peak=max(peak,scores[start+j]); }
  var sum=0.0;
  for (var j=0u;j<n;j++) {
    let v=exp(scores[start+j]-peak);
    scores[start+j]=v;
    sum+=v;
  }
  for (var j=0u;j<n;j++) { scores[start+j]/=sum; }
}

@compute @workgroup_size(64)
fn attend(@builtin(global_invocation_id) id: vec3u) {
  let i=id.x+p[0];
  if (i>=p[1]) { return; }
  let n=p[2]; let base=(i/n*3u+2u)*n;
  var sum=0.0;
  let row=(i/n/p[3]*n+i%n)*n;
  for (var j=0u;j<n;j++) { sum+=scores[row+j]*f32(x[base+j]); }
  y[i]=Scalar(sum);
}

@compute @workgroup_size(64)
fn point(@builtin(global_invocation_id) id: vec3u) {
  let i=id.x+p[0];
  if (i>=p[1]) { return; }
  switch p[2] {
    case 0u: { let v=f32(x[i]); y[i]=Scalar(v/(1.0+exp(-v))/0.596); }
    case 1u: { y[i]=Scalar((0.7*f32(x[i])+0.3*f32(w[i]))/sqrt(0.58)); }
    case 2u: { y[i]=clamp(x[i],Scalar(-256),Scalar(256)); }
    case 3u: { y[i]=Scalar(0.5*(f32(x[2u*i])+f32(x[2u*i+1u]))); }
    case 4u: { y[i]=x[i/2u]; }
    case 5u: { y[i]=x[i]+w[i]; }
    case 6u: { y[i]=Scalar((f32(x[i])+f32(w[i])+f32(b[i]))/3.0); }
    default: { y[i]=clamp(x[i],Scalar(-1),Scalar(1)); }
  }
}

// Replicate pad 5, stride-2 transpose, crop 15 each side => effective offset 5.
@compute @workgroup_size(64)
fn snakeUp(@builtin(global_invocation_id) id: vec3u) {
  let i=id.x+p[0];
  if (i>=p[1]) { return; }
  let n=p[2]; let c=i/(2u*n); let pos=i%(2u*n)+5u;
  var v=0.0;
  for (var j=pos%2u;j<12u;j+=2u) {
    let t=clamp((i32(pos)-i32(j))/2,0,i32(n)-1);
    v+=f32(w[j])*f32(x[c*n+u32(t)]);
  }
  v*=2.0;
  let u=sin(v*exp(f32(b[c])));
  y[i]=Scalar(v+u*u/(exp(f32(skip[c]))+1e-9));
}

@compute @workgroup_size(64)
fn lowpass(@builtin(global_invocation_id) id: vec3u) {
  let i=id.x+p[0];
  if (i>=p[1]) { return; }
  let n=p[2]; let base=i/n*2u*n;
  var v=0.0;
  for (var j=0u;j<12u;j++) {
    let t=clamp(i32(2u*(i%n)+j)-5,0,i32(2u*n)-1);
    v+=f32(w[j])*f32(x[base+u32(t)]);
  }
  y[i]=Scalar(v);
}
