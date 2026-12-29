// @ts-check
const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', {ignoreBOM:true});
let extra = 256;
export const alphabet = Array.from({length:256}, (_,i) =>
  String.fromCharCode(i>=33 && i<=126 || i>=161 && i<=172 || i>=174 ? i : extra++));
const bytes = new Map(alphabet.map((c,i)=>[c,i]));

export class ByteBpe {
  constructor(json, specials = {}) {
    const {vocab, merges} = json.model ?? json;
    this.ids = new Map(Object.entries(vocab));
    const added = json.added_tokens ?? json.addedTokens ?? [];
    this.special = new Map(Object.entries(specials));
    for (const [s,id] of this.ids) if (/^<\|[^|]+\|>$/.test(s)) this.special.set(s,id);
    for (const [content,id] of Array.isArray(added)
      ? added.map(t=>[t.content,t.id]) : Object.entries(added)) this.special.set(content,id);
    for (const [s,id] of this.special) this.ids.set(s,id);
    this.tokens = new Map([...this.ids].map(([s,id])=>[id,s]));
    if (this.special.has('')) throw TypeError('Empty special token');
    const escaped = [...this.special.keys()].sort((a,b)=>b.length-a.length)
      .map(s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&'));
    this.split = escaped.length ? new RegExp('('+escaped.join('|')+')','u') : null;
    this.ranks = new Map(merges.map((pair,i)=>[Array.isArray(pair)?pair.join(' '):pair,i]));
    this.cache = new Map();
  }

  word(text, suffix) {
    if (this.cache.has(text)) return this.cache.get(text);
    let symbols = Array.from(encoder.encode(text), b=>alphabet[b]);
    symbols[symbols.length-1] += suffix;
    while (symbols.length>1) {
      let best = Infinity, a, b;
      for (let i=1;i<symbols.length;i++) {
        const rank = this.ranks.get(symbols[i-1]+' '+symbols[i]);
        if (rank<best) { best=rank; a=symbols[i-1]; b=symbols[i]; }
      }
      if (best===Infinity) break;
      const next = [];
      for (let i=0;i<symbols.length;i++) {
        if (symbols[i]===a && symbols[i+1]===b) { next.push(a+b); i++; }
        else next.push(symbols[i]);
      }
      symbols=next;
    }
    const ids=symbols.map(s=>{
      if (!this.ids.has(s)) throw Error('Missing BPE token '+s);
      return this.ids.get(s);
    });
    if (this.cache.size<32768) this.cache.set(text,ids);
    return ids;
  }

  tokenize(text, pattern, suffix='', limit=Infinity) {
    const result=[];
    for (const part of this.split ? text.split(this.split) : [text]) {
      if (result.length>=limit) break;
      if (this.special.has(part)) result.push(this.special.get(part));
      else for (const [word] of part.matchAll(pattern)) {
        for (const id of this.word(word,suffix)) {
          result.push(id);
          if (result.length>=limit) return result;
        }
      }
    }
    return result;
  }

  decode(ids) {
    const data=[];
    for (const id of ids) {
      const token=this.tokens.get(id);
      if (token===undefined) throw Error('Unknown token '+id);
      if (this.special.has(token)) data.push(...encoder.encode(token));
      else for (const c of token) data.push(bytes.get(c));
    }
    return decoder.decode(Uint8Array.from(data));
  }
}
