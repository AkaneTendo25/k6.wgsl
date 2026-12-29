// Approximate RGB for scaled Hunyuan latents. Rows are input channels.
const basis=[
  [-.039,-.085,-.110],[.056,.057,.020],[.089,.066,.094],[-.016,.003,.055],
  [.032,.087,.060],[-.053,-.050,.037],[.093,.040,.012],[.064,.045,.009],
  [-.040,-.126,-.078],[-.037,-.095,-.100],[.035,.000,.058],[-.032,-.054,-.082],
  [-.060,-.063,-.092],[.038,.052,.043],[-.081,-.062,-.023],[.022,.032,.040],
].flat();

export function projectLatent(video,shape,frame=0) {
  if(shape?.length!==5||shape[0]!==1||shape[4]!==16) throw RangeError('Expected BTHWC with 16 channels');
  const [,t,height,width]=shape;
  const size=height*width;
  if(video.length!==t*size*16||!Number.isInteger(frame)||frame<0||frame>=t)
    throw RangeError('Expected BTHWC with 16 channels');
  const rgba=new Uint8ClampedArray(size*4);
  let j=frame*size*16;
  for(let i=0;i<rgba.length;i+=4) {
    let r=0,g=0,b=0;
    for(let k=0;k<48;k+=3) {
      const v=video[j++];
      r+=v*basis[k]; g+=v*basis[k+1]; b+=v*basis[k+2];
    }
    rgba[i]=128+180*r; rgba[i+1]=128+180*g; rgba[i+2]=128+180*b; rgba[i+3]=255;
  }
  return {width,height,rgba,frame};
}

export function sampleFilmstripLatents(video,shape) {
  const t=shape[1],length=Math.min(t,5);
  return Array.from({length},(_,i)=>projectLatent(video,shape,Math.round(i*(t-1)/Math.max(1,length-1))));
}
