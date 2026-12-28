import { LMStudioClient } from '@lmstudio/sdk';
import { randomUUID } from 'node:crypto';
import { pathToFileURL } from 'node:url';

const predictionKeys = {
	'llm.prediction.temperature': ['temperature'],
	'llm.prediction.topKSampling': ['top_k'],
	'llm.prediction.topPSampling': ['top_p', 1],
	'llm.prediction.minPSampling': ['min_p', 0],
	'llm.prediction.repeatPenalty': ['repeat_penalty', 1],
	'llm.prediction.llama.presencePenalty': ['presence_penalty', 0],
	'llm.prediction.llama.frequencyPenalty': ['frequency_penalty', 0],
	'llm.prediction.maxPredictedTokens': ['max_tokens', -1],
	'llm.prediction.reasoning.enableThinking': ['reasoning_effort']
};

export function predictionValues(config) {
	const values = {};
	const disabled = [];
	// Read the actual server fields, not the SDK's synthesized defaults for absent fields.
	for (const { key, value } of config.raw?.fields ?? []) {
		const mapping = predictionKeys[key];
		if (!mapping) continue;
		const [name, neutral] = mapping;
		if (value !== null && typeof value === 'object' && 'checked' in value) {
			if (value.checked) values[name] = value.value;
			else {
				disabled.push(name);
				if (neutral !== undefined) values[name] = neutral;
			}
		} else if (typeof value === 'number' || typeof value === 'boolean') values[name] = value;
	}
	return { values, disabled };
}

export function loadConfig(config, baseline = {}) {
	const result = { ...baseline };
	const fields = {
		context_length: 'contextLength',
		eval_batch_size: 'evalBatchSize',
		flash_attention: 'flashAttention',
		offload_kv_cache_to_gpu: 'offloadKVCacheToGpu'
	};
	for (const [key, sdkKey] of Object.entries(fields)) {
		if (Object.hasOwn(config, key)) result[sdkKey] = config[key];
	}
	if (Object.hasOwn(config, 'gpu_layers')) {
		const existing = baseline.llamaCppArgumentsOverride ?? {};
		result.llamaCppArgumentsOverride = {
			...existing,
			enabled: true,
			disabledParameters: [...new Set([...(existing.disabledParameters ?? []), '--n-gpu-layers'])],
			overrideParameters: [
				...(existing.overrideParameters ?? []).filter(
					({ key }) => !['--n-gpu-layers', '-ngl', '--gpu-layers'].includes(key)
				),
				{ key: '--n-gpu-layers', value: String(config.gpu_layers) }
			],
			excludeAllConfig: existing.excludeAllConfig ?? false
		};
	}
	return result;
}

export async function runOperation(request, client) {
	if (request.operation === 'load') {
		const model = await client.llm.load(request.model, {
			identifier: `webui-${randomUUID()}`,
			config: loadConfig(request.config, request.baseline),
			verbose: false
		});
		return { instance_id: model.identifier, load_config: await model.getLoadConfig() };
	}
	if (request.operation !== 'inspect') throw new Error('Unsupported SDK operation');
	const model = client.llm.createDynamicHandle(request.instance);
	const info = await model.getModelInfo();
	if (!info) throw new Error('Model is not loaded');
	const [prediction, load] = await Promise.all([
		model.getBasePredictionConfig(),
		model.getLoadConfig()
	]);
	const inference = predictionValues(prediction);
	return {
		inference: inference.values,
		inference_disabled: inference.disabled,
		load_config: load,
		model_info: info
	};
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
	let input = '';
	for await (const chunk of process.stdin) input += chunk;
	try {
		const request = JSON.parse(input);
		const client = new LMStudioClient({
			baseUrl: request.url.replace(/^http/, 'ws').replace(/\/$/, ''),
			...(request.token ? { apiToken: request.token } : {}),
			logger: { info() {}, warn() {}, error() {}, debug() {} }
		});
		const result = await runOperation(request, client);
		process.stdout.write(JSON.stringify({ result }), () => process.exit(0));
	} catch {
		process.stdout.write(
			JSON.stringify({
				error: 'LM Studio SDK operation failed; verify runtime/SDK compatibility and API token'
			}),
			() => process.exit(1)
		);
	}
}
