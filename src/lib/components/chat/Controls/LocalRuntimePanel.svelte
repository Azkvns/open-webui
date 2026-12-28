<script lang="ts">
	import { getContext, onMount } from 'svelte';
	import { localRuntime, type RuntimeStatus } from '$lib/apis/localRuntime';
	import { user } from '$lib/stores';
	import ParameterControl from './ParameterControl.svelte';
	const i18n: any = getContext('i18n');
	$: labels = {
		temperature: $i18n.t('settings.personal.general.parameters.temperature.label'),
		top_p: $i18n.t('settings.personal.general.parameters.topP.label'),
		top_k: $i18n.t('settings.personal.general.parameters.topK.label'),
		max_tokens: $i18n.t('settings.personal.general.parameters.maxTokens.label'),
		repeat_penalty: $i18n.t('settings.personal.general.parameters.repeatPenalty.label'),
		presence_penalty: $i18n.t('settings.personal.general.parameters.presencePenalty.label'),
		frequency_penalty: $i18n.t('settings.personal.general.parameters.frequencyPenalty.label'),
		reasoning_effort: $i18n.t('settings.personal.general.parameters.think.label'),
		gpu_layers: $i18n.t('settings.personal.general.parameters.numGpu.label'),
		context_length: $i18n.t('settings.personal.general.parameters.numCtx.label'),
		eval_batch_size: $i18n.t('settings.personal.general.parameters.numBatch.label')
	} as Record<string, string>;
	export let model: string;
	export let params: Record<string, any> = {};
	export let onParamChange: (key: string, value: unknown) => void = () => {};
	export let onSchema: (keys: string[]) => void = () => {};
	let status: RuntimeStatus | null = null;
	let draft: Record<string, number | boolean> = {};
	let initialized = false;
	let busy = false;
	let preparing = false;
	let error = '';
	let polling = false;
	let destroyed = false;
	$: instance =
		status?.instances.find((item) => item.id === status?.managed_instance) ?? status?.instances[0];
	const refresh = async (prepare = false) => {
		if (polling || destroyed) return;
		polling = true;
		preparing = prepare;
		try {
			status = await localRuntime(prepare ? 'prepare' : 'status', model);
			onSchema(Object.keys(status!.schema.inference));
			if (!initialized) {
				draft = { ...status!.desired };
				initialized = true;
			}
			error = status!.settings_error ?? '';
		} catch (reason) {
			error = String(reason);
		} finally {
			polling = false;
			preparing = false;
		}
	};
	onMount(() => {
		void refresh(true);
		const timer = setInterval(() => refresh(), 10000);
		return () => {
			destroyed = true;
			clearInterval(timer);
			onSchema([]);
		};
	});
	const setInference = (key: string, value: number | boolean | null) => {
		const spec = status?.schema.inference[key];
		const stored =
			key === 'reasoning_effort' && typeof value === 'boolean'
				? value
					? spec?.on_value
					: spec?.off_value
				: value;
		params = { ...params, [key]: stored };
		onParamChange(key, stored);
	};
	const displayedParam = (key: string) =>
		key === 'reasoning_effort' && typeof params[key] === 'string'
			? !['none', 'off'].includes(params[key])
			: params[key];
	const apply = async () => {
		busy = true;
		try {
			status = await localRuntime('configure', model, { config: draft });
			error = '';
		} catch (reason) {
			error = String(reason);
		} finally {
			busy = false;
		}
	};
</script>

<div class="space-y-3 py-2 text-xs">
	<div class="flex flex-wrap justify-between gap-2">
		<span class="font-medium">Mac · {status?.format?.toUpperCase() ?? 'llmster'}</span>
		<span
			>{busy || preparing
				? $i18n.t('Loading...')
				: status?.instances.length
					? $i18n.t('Loaded')
					: $i18n.t('Unloaded')}</span
		>
	</div>
	{#if error}<p role="alert" class="break-words text-red-600">{error}</p>{/if}
	{#if status}
		<p class="text-base-500">
			{$i18n.t('Sessions')}: {status.sessions} · {$i18n.t('Active requests')}: {status.active_requests}
			· {$i18n.t('Auto unload')}: {status.idle_seconds}s
		</p>
		<p class="text-base-500">
			{$i18n.t(
				'Unset parameters use runtime defaults. A dash means the runtime has not reported a value.'
			)}
		</p>
		<div class="space-y-2">
			<div class="font-medium">{$i18n.t('Inference parameters')}</div>
			{#each Object.entries(status.schema.inference) as [key, spec] (key)}
				<ParameterControl
					spec={{ ...spec, label: labels[key] ?? spec.label }}
					value={displayedParam(key)}
					actual={status.inference[key]}
					disabled={spec.disabled ?? false}
					onChange={(value) => setInference(key, value)}
				/>
			{/each}
		</div>
		<details class="space-y-2">
			<summary class="cursor-pointer py-2 font-medium">{$i18n.t('Model loading')}</summary>
			<p class="text-base-500">
				{$i18n.t(
					'Load settings are shared by all sessions. Apply reloads the model when it is loaded.'
				)}
			</p>
			{#each Object.entries(status.schema.load) as [key, spec] (key)}
				<ParameterControl
					spec={{ ...spec, label: labels[key] ?? spec.label }}
					value={draft[key]}
					actual={status.runtime_load[key] ?? instance?.config?.[key]}
					disabled={busy || $user?.role !== 'admin'}
					onChange={(value) => {
						const next = { ...draft };
						if (value === null) delete next[key];
						else next[key] = value;
						draft = next;
					}}
				/>
			{/each}
			{#if $user?.role === 'admin'}
				<button
					type="button"
					disabled={busy || status.active_requests > 0}
					on:click={apply}
					class="w-full rounded-lg bg-base-900 px-3 py-2 text-base-0 disabled:opacity-40 dark:bg-base-100 dark:text-base-900"
					>{$i18n.t('Apply')}</button
				>
			{/if}
		</details>
	{:else}
		<button type="button" on:click={() => refresh(true)}>{$i18n.t('Retry')}</button>
	{/if}
</div>
