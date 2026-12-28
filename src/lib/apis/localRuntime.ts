import { WEBUI_BASE_URL } from '$lib/constants';
import { getAccessToken } from '$lib/stores/session';

export type ParameterSpec = {
	label: string;
	description?: string;
	kind: 'number' | 'bool';
	min?: number;
	max?: number;
	step?: number;
	initial?: number | boolean;
	disabled?: boolean;
	on_value?: string;
	off_value?: string;
};

export type RuntimeStatus = {
	model: string;
	format: string;
	instances: { id: string; config: Record<string, number | boolean> }[];
	managed_instance: string | null;
	desired: Record<string, number | boolean>;
	last_inference: Record<string, number | boolean>;
	inference: Record<string, number | boolean>;
	inference_disabled: string[];
	runtime_load: Record<string, number | boolean>;
	settings_error?: string;
	active_requests: number;
	sessions: number;
	idle_seconds: number;
	schema: {
		inference: Record<string, ParameterSpec>;
		load: Record<string, ParameterSpec>;
	};
};

export async function localRuntime(
	operation: 'status' | 'prepare' | 'lease' | 'release' | 'configure',
	model: string,
	options: { session?: string; config?: Record<string, unknown> } = {}
) {
	const response = await fetch(`${WEBUI_BASE_URL}/openai/runtime/${operation}`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${getAccessToken()}` },
		body: JSON.stringify({ model, ...options }),
		keepalive: operation === 'release'
	});
	const data = await response.json();
	if (!response.ok)
		throw new Error(
			typeof data.detail === 'string' ? data.detail : 'Mac model service unavailable'
		);
	return data;
}

// Custom model aliases inherit their base provider's runtime marker.
export function managedModelIds(selected: string[], models: any[]): string[] {
	return [
		...new Set(
			selected.filter((id) => {
				const model = models.find((item) => item.id === id);
				const base = model?.info?.base_model_id;
				return model?.mac_agent || (base && models.find((item) => item.id === base)?.mac_agent);
			})
		)
	];
}
