// @ts-check

export class K6LiteConfig {
  /** @param {{isMultimodal?: boolean, audioScalingFactor?: number}} [options] */
  constructor({ isMultimodal = true, audioScalingFactor = 0.5302 } = {}) {
    Object.assign(this, {
      isMultimodal, visualCond: true, visualTokenTypeNumEmbeddings: 2,
      fixModulation: true, crossGates: true, caRope: true, qkNorm: 'rms',
      axesDims: [16, 24, 24], axesDimsA: [16, 24, 24], headDim: 64,
      scaleFactor: [1, 2, 2], audioFreqsScaling: 0.144, patchSize: [1, 2, 2],
      modelDim: 1792, modelDimA: 896, ffDim: 7168, ffDimA: 3584,
      timeDim: 512, timeDimA: 512, numTextBlocks: 2, numVisualBlocks: 32,
      inTextDim: 3584, inTextDim2: 768, textTokenPadding: true,
      inVisualDim: 16, inAudioDim: 40, outVisualDimBase: 16, outAudioDimBase: 40,
      outVisualDimExpanded: 16, outAudioDimExpanded: 40,
      audioScalingFactor, videoScalingFactor: 0.476986,
      numSteps: 50, shift: 5, guidanceWeight: 5, nGrid: 1, piFlow: false,
    });
  }
}

export class K6PiFlowConfig extends K6LiteConfig {
  constructor({ isMultimodal = true } = {}) {
    super();
    if (!isMultimodal) throw new Error('PiFlow requires fused AV');
    Object.assign(this, {
      piFlow: true, numSteps: 10, nGrid: 10, guidanceWeight: 1,
      finalStepSizeScale: 0.5, eps: 1e-6, numPolicySubsteps: 128,
      audioScalingFactor: 0.417, outVisualDimExpanded: 160, outAudioDimExpanded: 400,
    });
  }
}
