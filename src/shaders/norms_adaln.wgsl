// Modes: RMS, Layer, Group, Pixel, scale/shift, gated residual.
// Each group owns one reduction domain. Audio reads [B,D,3,T] and
// emits one contiguous [B,T,D] plane per dispatch.
struct Params {
  start:u32, width:u32, mode:u32, eps:f32, affine:u32, backward:u32,
  channels:u32, spatial:u32, repeatRows:u32, plane:u32, time:u32, rows:u32
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> w:array<f32>;
@group(0) @binding(3) var<storage,read> b:array<f32>;
@group(0) @binding(4) var<storage,read> dy:array<f32>;
@group(0) @binding(5) var<storage,read_write> out:array<f32>;
@group(0) @binding(6) var<storage,read_write> dx:array<f32>;
@group(0) @binding(7) var<storage,read_write> aux:array<f32>;
var<workgroup> partial:array<vec2f,128>;
fn reduce(lane:u32,value:vec2f)->vec2f{
  partial[lane]=value;
  workgroupBarrier();
  for(var s=64u;s>0;s/=2){
    if(lane<s){partial[lane]+=partial[lane+s];}
    workgroupBarrier();
  }
  let result=partial[0];
  workgroupBarrier();
  return result;
}
fn input(row:u32,j:u32)->f32{
  if(p.time==0){return x[row*p.width+j];}
  return x[((row/p.time*p.width+j)*3+p.plane)*p.time+row%p.time];
}
fn channel(i:u32)->u32{return (i/p.spatial)%p.channels;}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let row=p.start+g.x;
  let base=row*p.width;
  if(p.mode>=4){
    for(var j=lane;j<p.width;j+=128){
      let i=base+j; let c=row/p.repeatRows*p.width+j;
      if(p.mode==4){
        out[i]=x[i]*(1+w[c])+b[c];
        if(p.backward!=0){dx[i]=dy[i]*(1+w[c]);}
      }else{
        out[i]=x[i]+w[c]*b[i];
        if(p.backward!=0){dx[i]=dy[i]; aux[i]=dy[i]*w[c];}
      }
    }
    return;
  }
  let n=f32(p.width);
  var mean=0.0;
  if(p.mode==1 || p.mode==2){
    var sum=0.0;
    for(var j=lane;j<p.width;j+=128){sum+=input(row,j);}
    mean=reduce(lane,vec2f(sum,0)).x/n;
  }
  var sq=0.0;
  for(var j=lane;j<p.width;j+=128){
    let z=input(row,j)-mean;
    sq+=z*z;
  }
  let variance=reduce(lane,vec2f(sq,0)).x/n;
  let rms=sqrt(variance);
  let inv=select(inverseSqrt(variance+p.eps),1/(rms+p.eps),p.mode==3);
  var sums=vec2f(0);
  for(var j=lane;j<p.width;j+=128){
    let i=base+j;
    let z=(input(row,j)-mean)*inv;
    var weight=1.0; var bias=0.0;
    if(p.affine!=0){weight=w[channel(i)]; bias=b[channel(i)];}
    out[i]=z*weight+bias;
    if(p.backward!=0){
      aux[i]=z;
      sums+=dy[i]*weight*vec2f(1,z);
    }
  }
  if(p.backward!=0){
    let avg=reduce(lane,sums)/n;
    let correction=select(0.0,avg.x,p.mode==1 || p.mode==2);
    var proj=avg.y;
    if(p.mode==3 && rms>0){proj*=1+p.eps/rms;}
    for(var j=lane;j<p.width;j+=128){
      let i=base+j;
      var grad=dy[i];
      if(p.affine!=0){grad*=w[channel(i)];}
      dx[i]=inv*(grad-correction-(input(row,j)-mean)*inv*proj);
    }
  }
}

@group(0) @binding(8) var<storage,read_write> dw:array<f32>;
@group(0) @binding(9) var<storage,read_write> db:array<f32>;
// For RMS/Layer, x here contains the unscaled normalized activation.
@compute @workgroup_size(128)
fn params(@builtin(global_invocation_id) id:vec3u){
  let c=p.start*128+id.x;
  if(c>=p.rows/p.repeatRows*p.width){return;}
  var a=0.0; var shift=0.0;
  for(var j=0u;j<p.repeatRows;j++){
    let i=(c/p.width*p.repeatRows+j)*p.width+c%p.width;
    a+=dy[i]*x[i]; shift+=dy[i];
  }
  dw[c]=a; db[c]=shift;
}
@compute @workgroup_size(128)
fn interleave(@builtin(global_invocation_id) id:vec3u){
  let i=p.start*128+id.x;
  if(i>=p.rows*p.width){return;}
  let row=i/p.width;
  let j=((row/p.time*p.width+i%p.width)*3)*p.time+row%p.time;
  out[j]=x[i]; out[j+p.time]=w[i]; out[j+2*p.time]=b[i];
}
