<script lang="ts">
	import { onMount } from 'svelte';
	import { v4 as uuid } from 'uuid';
	import { localRuntime, managedModelIds } from '$lib/apis/localRuntime';
	import { getChatContext } from '$lib/components/chat/context';
	const { models } = getChatContext();
	export let selectedModels: string[] = [];
	let selected: string[] = [];
	let mounted = false;
	let requestRefresh = () => {};
	$: selected = managedModelIds(selectedModels, $models ?? []);
	$: if (mounted && selected) requestRefresh();

	onMount(() => {
		const session = uuid();
		let leased = new Set<string>();
		let running = false;
		let rerun = false;
		let stopped = false;
		const update = async () => {
			if (running) {
				rerun = true;
				return;
			}
			running = true;
			do {
				rerun = false;
				const targets = new Set(document.visibilityState === 'visible' && !stopped ? selected : []);
				for (const model of leased) {
					if (!targets.has(model)) {
						try {
							await localRuntime('release', model, { session });
						} catch {
							/* Lease expires if disconnected. */
						}
						leased.delete(model);
					}
				}
				for (const model of targets) {
					try {
						await localRuntime('lease', model, { session });
						leased.add(model);
					} catch {
						/* Retry on the next heartbeat, including after Mac wake. */
					}
				}
			} while (rerun);
			running = false;
		};
		requestRefresh = () => {
			void update();
		};
		mounted = true;
		void update();
		const timer = setInterval(update, 25000);
		const visibility = () => {
			void update();
		};
		const leaving = () => {
			stopped = true;
			void update();
		};
		const returned = () => {
			stopped = false;
			void update();
		};
		document.addEventListener('visibilitychange', visibility);
		window.addEventListener('pagehide', leaving);
		window.addEventListener('pageshow', returned);
		return () => {
			mounted = false;
			clearInterval(timer);
			document.removeEventListener('visibilitychange', visibility);
			window.removeEventListener('pagehide', leaving);
			window.removeEventListener('pageshow', returned);
			leaving();
		};
	});
</script>
