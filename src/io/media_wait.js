// Callers release the codec or media element in finally, including on timeout.
export async function waitMedia(operation,signal) {
  let timer,cancel;
  try {
    return await Promise.race([operation,new Promise((_,reject)=>{
      timer=setTimeout(()=>reject(Error('Media operation timed out')),30000);
      cancel=()=>reject(signal.reason);
      signal?.addEventListener('abort',cancel,{once:true});
      if(signal?.aborted) cancel();
    })]);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort',cancel);
  }
}
