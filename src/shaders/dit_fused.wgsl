// Forward only. Each vec4 packs four adjacent lanes of the scalar
// reduction tree. Collapse x+z and y+w last to retain the same order.
struct Params { start:u32, width:u32, repeatRows:u32, rows:u32, rotate:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<vec4f>;
@group(0) @binding(2) var<storage,read> weight:array<vec4f>;
@group(0) @binding(3) var<storage,read> other:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> y:array<vec4f>;
var<workgroup> partial:array<vec4f,128>;

fn reduce(id:u32,lane:u32,count:u32,value:vec4f)->f32 {
  partial[id]=value;
  workgroupBarrier();
  for(var s=count/2;s>0;s/=2){
    if(lane<s){partial[id]+=partial[id+s];}
    workgroupBarrier();
  }
  let v=partial[id-lane];
  workgroupBarrier();
  return (v.x+v.z)+(v.y+v.w);
}

@compute @workgroup_size(32)
fn ln_adaln(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let row=p.start+g.x;
  let base=row*p.width+lane;
  let param=row/p.repeatRows*p.width+lane;
  let n=f32(p.width*4);
  var values:array<vec4f,14>;
  var sum=vec4f(0);
  for(var j=0u;j<p.width/32;j++){
    values[j]=x[base+j*32];
    sum+=values[j];
  }
  let mean=reduce(lane,lane,32,sum)/n;
  var sq=vec4f(0);
  for(var j=0u;j<p.width/32;j++){
    values[j]-=vec4f(mean);
    sq+=values[j]*values[j];
  }
  let inv=inverseSqrt(reduce(lane,lane,32,sq)/n+1e-5);
  for(var j=0u;j<p.width/32;j++){
    let i=param+j*32;
    y[base+j*32]=(values[j]*inv)*(1+weight[i])+other[i];
  }
}

@compute @workgroup_size(128)
fn residual(@builtin(global_invocation_id) id:vec3u){
  let i=p.start*128+id.x;
  if(i>=p.rows*p.width){return;}
  let c=i/(p.width*p.repeatRows)*p.width+i%p.width;
  y[i]=x[i]+weight[c]*other[i];
}

// Eight independent 64-channel heads per group. Even the final
// incomplete group participates in every reduction barrier.
@compute @workgroup_size(128)
fn rms_transpose(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) id:u32){
  let row=(p.start+g.x)*8+id/16;
  let lane=id%16;
  let a=x[min(row,p.rows-1)*16+lane];
  let inv=inverseSqrt(reduce(id,lane,16,a*a)/64+1.1920928955078125e-7);
  if(row>=p.rows){return;}
  let token=row/p.width%p.repeatRows;
  let head=row/(p.width*p.repeatRows)*p.width+row%p.width;
  var z=(a*inv)*weight[lane];
  if(p.rotate!=0){
    let cs=other[token*16+lane];
    z=z*cs.xxzz+z.yxwz*cs.yyww*vec4f(-1,1,-1,1);
  }
  y[(head*p.repeatRows+token)*16+lane]=z;
}
