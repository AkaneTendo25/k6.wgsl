struct Params { start:u32, n:u32, mode:u32, t:f32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> b:array<f32>;
@group(0) @binding(3) var<storage,read> dy:array<f32>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;
@group(0) @binding(5) var<storage,read_write> dx:array<f32>;
@group(0) @binding(6) var<storage,read_write> db:array<f32>;

// Gaussian CDF via erf (Abramowitz & Stegun 7.1.26).
fn cdf(z:f32)->f32{
  let t=1/(1+0.23164189*abs(z));
  let poly=t*(0.254829592+t*(-0.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))));
  return 0.5+0.5*sign(z)*(1-poly*exp(-0.5*z*z));
}
@compute @workgroup_size(128)
fn gelu(@builtin(global_invocation_id) id:vec3u){
  let i=p.start*128+id.x;
  if(i<p.n){y[i]=x[i]*cdf(x[i]);}
}
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) id:vec3u){
  let i=p.start*128+id.x;
  if(i>=p.n){return;}
  let z=x[i]; let g=dy[i];
  if(p.mode==0){
    let c=cdf(z);
    y[i]=z*c; dx[i]=g*(c+z*0.3989422804*exp(-0.5*z*z));
  }else if(p.mode==5){
    let s=inverseSqrt((1-p.t)*(1-p.t)+p.t*p.t);
    y[i]=mix(z,b[i],p.t)*s; dx[i]=g*(1-p.t)*s; db[i]=g*p.t*s;
  }else if(p.mode==6){
    let err=z-b[i];
    y[i]=err*err; dx[i]=2*err/f32(p.n);
  }else{
    let t=select(1.0,1.702,p.mode==1)*z;
    let a=1/(1+exp(-t));
    var factor=select(1.0,1/0.596,p.mode==4);
    if(p.mode==3){factor=b[i]; db[i]=g*z*a;}
    y[i]=z*a*factor;
    dx[i]=g*factor*a*(1+t*(1-a));
  }
}
var<workgroup> sums:array<f32,256>;
@compute @workgroup_size(256)
fn mean(@builtin(local_invocation_index) lane:u32){
  var sum=0.0;
  for(var i=lane;i<p.n;i+=256){sum+=x[i];}
  sums[lane]=sum;
  workgroupBarrier();
  for(var j=128u;j>0;j/=2){
    if(lane<j){sums[lane]+=sums[lane+j];}
    workgroupBarrier();
  }
  if(lane==0){y[0]=sums[0]/f32(p.n);}
}
