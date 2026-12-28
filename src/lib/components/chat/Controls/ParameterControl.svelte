<script lang="ts">
	import { getContext } from 'svelte';
	import Switch from '$lib/components/common/Switch.svelte';
	import type { ParameterSpec } from '$lib/apis/localRuntime';
	const i18n: any = getContext('i18n');
	export let spec: ParameterSpec;
	export let value: number | boolean | null | undefined = undefined;
	export let actual: number | boolean | undefined = undefined;
	export let disabled = false;
	export let actualLabel: 'Applied' | 'Last request' = 'Applied';
	$: translatedActualLabel =
		actualLabel === 'Applied' ? $i18n.t('Applied') : $i18n.t('Last request');
	export let inheritActual = true;
	export let onChange: (value: number | boolean | null) => void = () => {};
	$: enabled = value !== undefined && value !== null;
	$: displayed = enabled ? value : inheritActual ? actual : undefined;
	const changeNumber = (event: Event) => {
		const input = event.currentTarget as HTMLInputElement;
		if (input.value !== '' && input.validity.valid && Number.isFinite(input.valueAsNumber)) {
			onChange(input.valueAsNumber);
		} else input.value = String(displayed ?? '');
	};
</script>

<div class="space-y-2 rounded-lg border border-base-200 p-3 dark:border-base-800">
	<div class="flex items-center justify-between gap-2">
		<span class="text-xs font-medium" title={spec.description}>{spec.label}</span>
		<Switch
			state={spec.kind === 'bool' ? Boolean(displayed) : enabled}
			{disabled}
			ariaLabel={spec.label}
			on:change={(event) =>
				spec.kind === 'bool'
					? onChange(event.detail)
					: onChange(event.detail ? (actual ?? spec.initial ?? spec.min ?? 0) : null)}
		/>
	</div>
	<div class="flex items-center justify-between gap-2 text-xs text-base-500 dark:text-base-400">
		<span>{enabled ? $i18n.t('Custom') : $i18n.t('Default')}</span>
		<output class="font-mono tabular-nums"
			>{displayed === undefined
				? '—'
				: typeof displayed === 'boolean'
					? displayed
						? $i18n.t('On')
						: $i18n.t('Off')
					: displayed}</output
		>
	</div>
	{#if spec.kind === 'bool'}
		{#if enabled}<button
				type="button"
				{disabled}
				on:click={() => onChange(null)}
				class="text-xs text-base-500">{$i18n.t('Default')}</button
			>{/if}
	{:else}
		<div class="flex items-center gap-3">
			{#if typeof spec.max === 'number'}
				<input
					type="range"
					min={spec.min}
					max={spec.max}
					step={spec.step ?? 1}
					value={Number(displayed ?? spec.initial ?? spec.min)}
					disabled={disabled || !enabled}
					aria-label={spec.label}
					on:input={changeNumber}
					class="min-w-0 flex-1 accent-base-700 disabled:opacity-40"
				/>
			{/if}
			<input
				type="number"
				min={spec.min}
				max={spec.max}
				step={spec.step ?? 1}
				value={displayed === undefined ? '' : Number(displayed)}
				disabled={disabled || !enabled}
				aria-label={spec.label + ' ' + $i18n.t('Value')}
				on:change={changeNumber}
				class="w-20 rounded border border-base-200 bg-transparent px-1 py-1 text-right text-xs disabled:opacity-40 dark:border-base-700"
			/>
		</div>
		<div class="flex justify-between font-mono text-[0.6875rem] text-base-400" aria-hidden="true">
			<span>{spec.min}</span><span>{spec.max}</span>
		</div>
	{/if}
	{#if actual !== undefined}
		<p class="text-[0.6875rem] text-base-500">{translatedActualLabel}: {String(actual)}</p>
	{/if}
</div>
