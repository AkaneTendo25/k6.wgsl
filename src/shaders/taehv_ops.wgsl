// Contiguous NTCHW. The temporal projection writes stride*C channels in
// frame-major order, so TGrow itself only changes the host shape.
@compute @workgroup_size(64)
fn conv(@builtin(global_invocation_id) id: vec3u) {
  if (p[7]==1) { convolve(id.x,1); }
  else { convolve(id.x,3); }
}

fn convolve(index:u32, K:u32) {
  let i = p[0]+index;
  if (i>=p[1]) { return; }
  let T=p[2]; let C=p[3]; let H=p[4]; let W=p[5];
  let O=p[6]; let scale=p[8]; let flags=p[9];
  // Share each input sample across four output filters. Grow projects
  // before nearest-neighbor expansion, so each dot product runs only once.
  let lanes=select(1u,4u,O%4==0);
  let oc=(i/(H*W)*lanes)%O; let frame=i/(H*W)*lanes/O;
  let row=i/W%H;
  let col=i%W;
  let inputs=select(C,2*C,(flags&1u)!=0u);
  var sum=vec4f(0);
  if ((flags&2u)!=0u) {
    for(var l=0u;l<lanes;l++){sum[l]=f32(b[oc+l]);}
  }
  let stride=inputs*K*K;
  for (var c=0u;c<inputs;c++) {
    let boundary=c>=C && frame%T==0u;
    if (boundary && (flags&64u)==0u) { break; }
    let base=(frame*C+c%C-select(0u,C,c>=C))*H*W;
    for (var r=0u;r<K;r++) {
      let h=row+r-K/2;
      if (h>=H) { continue; }
      for (var s=0u;s<K;s++) {
        let j=col+s-K/2;
        if (j>=W) { continue; }
        var a=0.0;
        if (boundary) {
          a=f32(skip[((T-1)*C+c%C)*H*W+h*W+j]);
        } else {
          a=f32(x[base+h*W+j]);
        }
        if ((flags&4u)!=0u) { a=3.0*tanh(a/3.0); }
        let j0=((oc*inputs+c)*K+r)*K+s;
        if(lanes==4){
          let coeff=vec4f(vec4<Scalar>(w[j0],w[j0+stride],w[j0+2*stride],w[j0+3*stride]));
          sum=fma(vec4f(a),coeff,sum);
        } else { sum.x=fma(a,f32(w[j0]),sum.x); }
      }
    }
  }
  for(var l=0u;l<lanes;l++){
    let j=(((frame*O+oc+l)*H+row)*W*scale+col)*scale;
    var value=sum[l];
    if ((flags&8u)!=0u) { value+=f32(skip[j]); }
    if ((flags&16u)!=0u) { value=max(value,0.0); }
    if ((flags&32u)!=0u) { value=clamp(value,0.0,1.0); }
    y[j]=Scalar(value);
    if(scale==2) {
      y[j+1]=Scalar(value);
      y[j+2*W]=Scalar(value);
      y[j+2*W+1]=Scalar(value);
    }
  }

}
