// @ts-check

export class PipelineCache {
  /** @param {GPUDevice} device */
  constructor(device, { baseUrl = new URL('../shaders/', import.meta.url).href } = {}) {
    this.device = device;
    this.base = new URL(baseUrl, location.href);
    this.pipelines = new Map();
    this.modules = new Map();
  }

  /** @param {string} shaderPath */
  async load(shaderPath, halfWeights = false, tile = 128, depth = 16) {
    const url = new URL(shaderPath, this.base);
    if (url.origin !== location.origin) throw new Error('Only local WGSL is allowed');
    const response = await fetch(url, { redirect: 'error', mode: 'same-origin' });
    if (!response.ok) throw new Error(shaderPath + ': HTTP ' + response.status);
    let code = await response.text();
    if (tile !== 128) code = code.replace('const SIDE = 128u;', `const SIDE = ${tile}u;`);
    if (depth !== 16) code = code.replace('const DEPTH = 16u;', `const DEPTH = ${depth}u;`);
    if (halfWeights) code = 'enable f16;\n' + code.replace('alias Weight = f32;', 'alias Weight = f16;');
    const module = this.device.createShaderModule({ label: shaderPath, code });
    const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
    if (errors.length) throw new Error(errors.map(m =>
      [shaderPath, m.lineNum, m.linePos, m.message].join(':')).join('\n'));
    return module;
  }

  /** Defines are WGSL override constants.
   * @param {string} shaderPath
   * @param {{entryPoint?:string, constants?:Record<string,number>, defines?:Record<string,number>}} [options]
   * @returns {Promise<GPUComputePipeline>} */
  get(shaderPath, { entryPoint = 'main', constants = {}, defines = {} } = {}) {
    const values = { ...defines, ...constants };
    const key = JSON.stringify([shaderPath, entryPoint, Object.entries(values).sort()]);
    // Only raw INT8 and half weights round-trip through shared f16 exactly.
    const halfWeights = shaderPath === 'qmatmul_tiled.wgsl' &&
      (values.TYPE === 1 || values.ROW_SCALE === 1) && this.device.features.has('shader-f16');
    // Specialize the workgroup geometry and shared arrays together.
    const tiled = shaderPath === 'qmatmul_thin.wgsl' || shaderPath === 'qmatmul_tiled_bwd.wgsl';
    const tile = tiled ? values.TILE ?? 128 : 128;
    if (![32,64,128].includes(tile)) throw new RangeError('Invalid GEMM tile size');
    if (tiled) delete values.TILE;
    const depth = shaderPath === 'qmatmul_thin.wgsl' ? values.DEPTH ?? 16 : 16;
    if (![16,32].includes(depth)) throw new RangeError('Invalid GEMM depth');
    if (shaderPath === 'qmatmul_thin.wgsl') delete values.DEPTH;
    const moduleKey = shaderPath + (halfWeights ? ':f16' : '') + ':' + tile + ':' + depth;
    if (!this.modules.has(moduleKey)) {
      this.modules.set(moduleKey, this.load(shaderPath, halfWeights, tile, depth).catch(error => {
        this.modules.delete(moduleKey);
        throw error;
      }));
    }
    if (!this.pipelines.has(key)) {
      this.pipelines.set(key, this.modules.get(moduleKey).then(module =>
        this.device.createComputePipelineAsync({
          label: shaderPath + '/' + entryPoint, layout: 'auto',
          compute: { module, entryPoint, constants: values },
        })).catch(error => {
          this.pipelines.delete(key);
          throw error;
        }));
    }
    return this.pipelines.get(key);
  }
}
