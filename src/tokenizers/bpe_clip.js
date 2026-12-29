// @ts-check
import { ByteBpe } from './byte_bpe.js';

const bos=49406, eos=49407;
const pattern=/'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+/gu;
function unescapeHtml(text) {
  const box=globalThis.document?.createElement('textarea');
  return text.replace(/&(?:#[xX][\da-fA-F]+|#\d+|[a-zA-Z]\w*);?/g, entity=>{
    if (box) {
      box.innerHTML=entity;
      return box.value;
    }
    const name=entity.slice(1).replace(/;$/,'');
    if (name.startsWith('#')) {
      const code=Number(name.slice(1).replace(/^x/i,'0x'));
      return code>0 && code<=0x10ffff ? String.fromCodePoint(code) : '\ufffd';
    }
    return new Map(Object.entries({amp:'&',lt:'<',gt:'>',quot:'"',apos:"'",nbsp:' ',copy:'©'})).get(name) ?? entity;
  });
}

export class ClipBpeTokenizer extends ByteBpe {
  constructor(json) {
    super(json,{'<|startoftext|>':bos,'<|endoftext|>':eos});
  }
  encodePrompt(prompt) {
    const text=unescapeHtml(unescapeHtml(prompt)).trim().replace(/\s+/gu,' ').toLowerCase();
    const tokens=[bos,...this.tokenize(text,pattern,'</w>',75),eos];
    const inputIds=new Uint32Array(77).fill(eos);
    inputIds.set(tokens);
    return {inputIds,
      attentionMask:new Uint8Array(77).fill(1,0,tokens.length)};
  }
  encode(text) { return this.encodePrompt(text).inputIds; }
  decode(ids) { return super.decode(ids).replaceAll('</w>',' ').trim(); }
}
