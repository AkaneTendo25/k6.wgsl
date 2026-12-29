// @ts-check
export class NotImplementedError extends Error {
  /** @param {string} area @param {string} symbol */
  constructor(area, symbol) {
    const code = 'ERR_NOT_IMPLEMENTED:' + area + ':' + symbol;
    super(code);
    this.name = 'NotImplementedError';
    this.code = code;
  }
}
