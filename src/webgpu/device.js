// @ts-check

/** @param {GPUAdapter | null} adapter */
export function assertHardwareAdapter(adapter) {
  if (!adapter) {
    const ua = globalThis.navigator?.userAgent ?? '';
    const browser = /Firefox\//i.test(ua) ? 'Firefox'
      : /YaBrowser\//i.test(ua) ? 'Yandex Browser'
      : /Edg\//i.test(ua) ? 'Edge'
      : /Chrome\//i.test(ua) ? 'Chrome' : 'this browser';
    const hint = browser === 'Chrome' || browser === 'Edge'
      ? 'check chrome://gpu and enable hardware acceleration'
      : 'open this page in Chrome/Edge 136+ with hardware GPU enabled';
    throw new Error(`No WebGPU GPU adapter found in ${browser} — ${hint}`);
  }
  const info = adapter.info;
  const fallback = info?.isFallbackAdapter ?? adapter.isFallbackAdapter;
  if (fallback === true) {
    throw new Error('Hardware WebGPU adapter required (software fallback adapter rejected)');
  }
  if (fallback !== false || typeof info?.vendor !== 'string' || info.vendor === '') {
    throw new Error('Hardware WebGPU adapter required');
  }
}

const targets = {
  maxBufferSize: 2 ** 31, maxStorageBufferBindingSize: 2 ** 31 - 4,
  maxComputeWorkgroupStorageSize: 32768, maxComputeInvocationsPerWorkgroup: 1024,
  maxComputeWorkgroupSizeX: 1024, maxComputeWorkgroupSizeY: 1024,
  maxComputeWorkgroupSizeZ: 64, maxStorageBuffersPerShaderStage: 16,
};

/** @param {{requiredLimits?: Record<string,number>, onLost?: (info: GPUDeviceLostInfo)=>void}} [options] */
export async function initWebGPU({ requiredLimits = {}, onLost } = {}) {
  if (!globalThis.navigator?.gpu) {
    throw new Error('WebGPU is not available in this browser — open in Chrome/Edge 136+ with hardware GPU');
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
    ?? await navigator.gpu.requestAdapter();
  assertHardwareAdapter(adapter);
  const limits = Object.fromEntries(Object.entries({ ...targets, ...requiredLimits })
    .map(([key, n]) => [key, Math.min(n, adapter.limits[key])]));
  /** @type {GPUFeatureName[]} */
  const optional = ['shader-f16', 'subgroups', 'timestamp-query'];
  const device = await adapter.requestDevice({
    requiredLimits: limits, requiredFeatures: optional.filter(f => adapter.features.has(f)),
  });
  const { features } = device;
  let lost = null;
  device.lost.then(info => {
    lost = info;
    if (info.reason !== 'destroyed') onLost?.(info);
  });
  return {
    adapter, device, info: adapter.info, limits: device.limits, features,
    hasTimestampQuery: features.has('timestamp-query'), hasF16: features.has('shader-f16'),
    hasDp4a: navigator.gpu.wgslLanguageFeatures?.has('packed_4x8_integer_dot_product') ?? false,
    hasSubgroups: features.has('subgroups'), get lost() { return lost; },
    destroy: () => device.destroy(),
  };
}
