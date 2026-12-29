// @ts-check
import { ByteBpe } from './byte_bpe.js';

export const QWEN_PROMPT_TEMPLATE = `<|im_start|>system
You are a promt engineer. Describe the video in detail.
Describe how the camera moves or shakes, describe the zoom and view angle, whether it follows the objects.
Describe the location of the video, main characters or objects and their action.
Describe the dynamism of the video and presented actions.
Name the visual style of the video: whether it is a professional footage, user generated content, some kind of animation, video game or scren content.
Describe the visual effects, postprocessing and transitions if they are presented in the video.
Pay attention to the order of key actions shown in the scene.<|im_end|>
<|im_start|>user
{}<|im_end|>`;
export const QWEN_CROP_START = 129;
export const QWEN_MAX_INPUT_LENGTH = 1153;
export const QWEN_MAX_CROPPED_LENGTH = 1024;
const pattern=/'(?:[sStdDmM]|[rR][eE]|[vV][eE]|[lL][lL])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

export class QwenBpeTokenizer extends ByteBpe {
  encode(text, maxLength=Infinity) {
    return Uint32Array.from(this.tokenize(text.normalize('NFC'),pattern,'',maxLength));
  }
  encodePrompt(prompt, {maxLength=QWEN_MAX_INPUT_LENGTH,padToMax=true,
    padTokenId=this.ids.get('<|endoftext|>')??151643}={}) {
    const tokens=this.encode(QWEN_PROMPT_TEMPLATE.replace('{}',()=>prompt),maxLength);
    const inputIds=new Uint32Array(padToMax?maxLength:tokens.length).fill(padTokenId);
    inputIds.set(tokens);
    return {inputIds,attentionMask:new Uint8Array(inputIds.length).fill(1,0,tokens.length),
      cropStart:QWEN_CROP_START};
  }
}
