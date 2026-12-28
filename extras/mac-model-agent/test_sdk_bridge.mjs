import assert from 'node:assert/strict';
import test from 'node:test';
import { LMStudioClient } from '@lmstudio/sdk';
import { loadConfig, predictionValues, runOperation } from './sdk_bridge.mjs';

test('reads actual inference fields, preserves zero and false, and ignores SDK fallback guesses', () => {
	assert.deepEqual(
		predictionValues({
			temperature: 0.8,
			raw: {
				fields: [
					{ key: 'llm.prediction.temperature', value: 0 },
					{ key: 'llm.prediction.reasoning.enableThinking', value: false },
					{ key: 'unrelated.secret', value: 'not exposed' }
				]
			}
		}),
		{ values: { temperature: 0, reasoning_effort: false }, disabled: [] }
	);
	assert.deepEqual(predictionValues({ temperature: 0.8 }), { values: {}, disabled: [] });
});

test('represents disabled runtime filters and an unlimited response without inventing defaults', () => {
	assert.deepEqual(
		predictionValues({
			raw: {
				fields: [
					{ key: 'llm.prediction.maxPredictedTokens', value: { checked: false, value: 200 } },
					{ key: 'llm.prediction.repeatPenalty', value: { checked: false, value: 1.2 } },
					{ key: 'llm.prediction.topPSampling', value: { checked: true, value: 0.87 } }
				]
			}
		}),
		{
			values: { max_tokens: -1, repeat_penalty: 1, top_p: 0.87 },
			disabled: ['max_tokens', 'repeat_penalty']
		}
	);
});

test('sets exact GPU layer count and retains existing independent load settings', () => {
	const result = loadConfig(
		{ gpu_layers: 21, context_length: 100000 },
		{
			llamaKCacheQuantizationType: 'q8_0',
			llamaCppArgumentsOverride: {
				enabled: true,
				disabledParameters: ['--threads'],
				overrideParameters: [
					{ key: '--threads', value: '4' },
					{ key: '--n-gpu-layers', value: '10' }
				]
			}
		}
	);
	assert.equal(result.contextLength, 100000);
	assert.equal(result.llamaKCacheQuantizationType, 'q8_0');
	assert.deepEqual(result.llamaCppArgumentsOverride.overrideParameters, [
		{ key: '--threads', value: '4' },
		{ key: '--n-gpu-layers', value: '21' }
	]);
	assert.ok(result.llamaCppArgumentsOverride.disabledParameters.includes('--n-gpu-layers'));
});

test('does not inject GPU or context settings when no override was requested', () => {
	assert.deepEqual(loadConfig({}), {});
});

test('uses the real SDK base prediction and load configuration RPCs without JIT loading', async () => {
	const calls = [];
	const info = {
		type: 'llm',
		modelKey: 'example/model',
		format: 'gguf',
		identifier: 'loaded',
		instanceReference: 'ref',
		engine: 'llama.cpp',
		displayName: 'Model',
		publisher: 'example',
		path: 'example/model.gguf',
		sizeBytes: 0,
		indexedModelIdentifier: 'example/model',
		deviceIdentifier: null,
		ttlMs: null,
		lastUsedTime: null,
		vision: false,
		trainedForToolUse: false,
		maxContextLength: 131072,
		contextLength: 20000
	};
	const client = new LMStudioClient({
		disableConnection: true,
		llmPort: {
			async callRpc(name) {
				calls.push(name);
				if (name === 'getModelInfo') return info;
				if (name === 'getBasePredictionConfig')
					return {
						fields: [
							{ key: 'llm.prediction.temperature', value: 0.23 },
							{ key: 'llm.prediction.reasoning.enableThinking', value: false }
						]
					};
				if (name === 'getLoadConfig')
					return {
						fields: [
							{ key: 'llm.load.contextLength', value: 20000 },
							{ key: 'llm.load.llama.acceleration.offloadRatio', value: 0.75 }
						]
					};
				throw new Error(name);
			}
		}
	});
	const result = await runOperation({ operation: 'inspect', instance: 'loaded' }, client);
	assert.equal(result.inference.temperature, 0.23);
	assert.equal(result.inference.reasoning_effort, false);
	assert.equal(result.load_config.contextLength, 20000);
	assert.equal(result.load_config.gpu.ratio, 0.75);
	assert.ok(calls.includes('getBasePredictionConfig'));
	assert.ok(calls.includes('getLoadConfig'));
});

test('loads with a unique instance identifier and exact GPU layers through the SDK', async () => {
	let received;
	const result = await runOperation(
		{ operation: 'load', model: 'example', config: { gpu_layers: 0 } },
		{
			llm: {
				async load(key, options) {
					received = { key, options };
					return {
						identifier: options.identifier,
						async getLoadConfig() {
							return options.config;
						}
					};
				}
			}
		}
	);
	assert.equal(received.key, 'example');
	assert.match(result.instance_id, /^webui-/);
	assert.equal(received.options.config.llamaCppArgumentsOverride.overrideParameters[0].value, '0');
});
