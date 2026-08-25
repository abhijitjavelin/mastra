import { createAnthropic } from '@ai-sdk/anthropic-v6';
import { createOpenAICompatible } from '@ai-sdk/openai-compatible-v6';
import { MastraError } from '../../../error/index.js';
import { MastraModelGateway } from './base.js';
import type { ProviderConfig, GatewayLanguageModel, GatewayAuthRequest, GatewayAuthResult } from './base.js';
import { MASTRA_USER_AGENT } from './constants.js';

/**
 * Header the Highflame AI Gateway authenticates on.
 *
 * Deliberately NOT `Authorization`. On Highflame's LLM mount `Authorization`
 * belongs to the caller's UPSTREAM provider credential (BYOK), which the
 * gateway forwards untouched to the model provider. Putting the Highflame
 * credential there would both fail to authenticate and ship a Highflame key to
 * OpenAI/Anthropic. The two credentials need two slots.
 */
const HIGHFLAME_API_KEY_HEADER = 'x-highflame-apikey';

const HIGHFLAME_API_KEY_ENV = 'HIGHFLAME_API_KEY';
const HIGHFLAME_GATEWAY_URL_ENV = 'HIGHFLAME_GATEWAY_URL';
const HIGHFLAME_PROJECT_ID_ENV = 'HIGHFLAME_PROJECT_ID';

/**
 * Optional BYOK provider key. When set it rides on `Authorization` and the
 * gateway forwards it to the upstream provider, so the caller pays the provider
 * directly. When unset the gateway resolves a credential for the tenant itself
 * (its "brokered" mode).
 */
const HIGHFLAME_PROVIDER_KEY_ENV = 'HIGHFLAME_PROVIDER_KEY';

const DEFAULT_BASE_URL = 'https://api.highflame.ai/v1/ai-gateway/llm';

/**
 * Providers the gateway routes, with a representative model per provider.
 *
 * This catalog is static. Highflame exposes `GET /v1/models`, but that endpoint
 * currently always routes to OpenAI regardless of the requested provider
 * (highflame-firehog#518), so it cannot yet enumerate a tenant's real
 * providers. Once that is fixed this should become a live fetch, the way
 * NetlifyGateway fetches its provider list.
 *
 * Model ids rot as vendors rotate catalogs; `models` is advisory for pickers,
 * and any `provider/model` string the tenant has configured still routes.
 */
const STATIC_PROVIDER_MODELS: Record<string, string[]> = {
  openai: ['gpt-5.3', 'gpt-5.3-mini', 'o4'],
  anthropic: ['claude-opus-5', 'claude-sonnet-5', 'claude-haiku-4-5'],
  gemini: ['gemini-3.1-pro', 'gemini-3.1-flash'],
  vertex: ['gemini-3.1-pro'],
  bedrock: ['us.anthropic.claude-sonnet-5', 'amazon.nova-pro'],
  azure: ['gpt-5.3'],
  groq: ['llama-4-70b'],
  mistral: ['mistral-large'],
  deepseek: ['deepseek-chat'],
  xai: ['grok-4'],
  together: ['meta-llama/Llama-4-70b'],
  zai: ['glm-5'],
  ollama: ['llama4'],
};

/**
 * Highflame AI Gateway — a security reverse proxy for LLM and MCP traffic.
 *
 * Routing an agent through it adds inline prompt/response scanning, Cedar
 * policy enforcement, and per-request telemetry, without changing the wire
 * format the agent already speaks.
 *
 * Model ids are `provider/model` (e.g. `openai/gpt-5.3`), matching how the
 * gateway itself routes.
 */
export class HighflameGateway extends MastraModelGateway {
  readonly id = 'highflame';
  readonly name = 'Highflame AI Gateway';

  async fetchProviders(): Promise<Record<string, ProviderConfig>> {
    const models: string[] = [];
    for (const [providerId, providerModels] of Object.entries(STATIC_PROVIDER_MODELS)) {
      for (const model of providerModels) {
        models.push(`${providerId}/${model}`);
      }
    }

    const config: ProviderConfig = {
      name: 'Highflame',
      gateway: this.id,
      models,
      apiKeyEnvVar: HIGHFLAME_API_KEY_ENV,
      apiKeyHeader: HIGHFLAME_API_KEY_HEADER,
      url: this.resolveBaseUrl(),
      docUrl: 'https://docs.highflame.ai/ai-gateway',
    };

    // Keyed by the gateway id so the registry generator does not double the
    // prefix — same convention NetlifyGateway uses.
    return { highflame: config };
  }

  /**
   * Base URL for the gateway's LLM mount, with no trailing slash.
   *
   * The SDK appends its own standard path (`/v1/chat/completions`,
   * `/v1/messages`), so a base that already ends in `/v1` would produce
   * `/v1/v1/chat/completions` and 404. `HIGHFLAME_PROJECT_ID` scopes requests
   * to a sub-tenant project.
   */
  private resolveBaseUrl(envVars?: Record<string, string> | typeof process.env): string {
    const configured = envVars?.[HIGHFLAME_GATEWAY_URL_ENV] || process.env[HIGHFLAME_GATEWAY_URL_ENV];
    const base = (configured || DEFAULT_BASE_URL).replace(/\/+$/, '');

    const projectId = envVars?.[HIGHFLAME_PROJECT_ID_ENV] || process.env[HIGHFLAME_PROJECT_ID_ENV];

    return projectId ? `${base}/${projectId}` : base;
  }

  async buildUrl(_modelId: string, envVars?: Record<string, string>): Promise<string> {
    return this.resolveBaseUrl(envVars);
  }

  async getApiKey(modelId: string): Promise<string> {
    const apiKey = process.env[HIGHFLAME_API_KEY_ENV];

    if (!apiKey) {
      throw new MastraError({
        id: 'HIGHFLAME_GATEWAY_NO_API_KEY',
        domain: 'LLM',
        category: 'USER',
        text:
          `Missing ${HIGHFLAME_API_KEY_ENV} environment variable required for model: ${modelId}. ` +
          `Create a gateway credential in Highflame Studio under AI Gateway.`,
      });
    }

    return apiKey;
  }

  /**
   * Put the Highflame credential on its own header and leave `Authorization`
   * for the optional BYOK provider key.
   *
   * Returning `apiKey` only when a BYOK key is actually configured is the point
   * of this hook: if the Highflame credential were returned as `apiKey`, the AI
   * SDK would send it as `Authorization: Bearer …`, which the gateway forwards
   * upstream as if it were a provider key.
   */
  async resolveAuth(request: GatewayAuthRequest): Promise<GatewayAuthResult> {
    const apiKey = await this.getApiKey(request.routerId);
    const providerKey = process.env[HIGHFLAME_PROVIDER_KEY_ENV];

    return {
      ...(providerKey ? { apiKey: providerKey } : {}),
      headers: { [HIGHFLAME_API_KEY_HEADER]: apiKey },
      source: 'gateway',
    };
  }

  async resolveLanguageModel({
    modelId,
    providerId,
    apiKey,
    headers,
  }: {
    modelId: string;
    providerId: string;
    apiKey: string;
    headers?: Record<string, string>;
  }): Promise<GatewayLanguageModel> {
    const baseURL = await this.buildUrl(`${providerId}/${modelId}`);

    // The gateway credential is read from the environment, NEVER from the
    // incoming `headers`. Taking it from headers would let a caller inject
    // `x-highflame-apikey` and have it used as the gateway credential — the
    // same defect as mastra#21780, where caller headers overrode Mastra's own
    // gateway authorization. The environment is the only authoritative source.
    const highflameKey = await this.getApiKey(modelId);
    const byokKey = process.env[HIGHFLAME_PROVIDER_KEY_ENV] ?? '';
    const usingByok = apiKey === byokKey && byokKey !== '';

    // Order matters: the caller's headers are spread FIRST so the Highflame
    // credential below cannot be displaced by one of the same name (mastra#21780).
    const gatewayHeaders: Record<string, string> = {
      'User-Agent': MASTRA_USER_AGENT,
      ...headers,
      [HIGHFLAME_API_KEY_HEADER]: highflameKey,
    };

    // The gateway routes on `provider/model`, so the provider must stay in the
    // model id rather than being absorbed into the base URL.
    const qualifiedModel = `${providerId}/${modelId}`;

    if (providerId === 'anthropic' || providerId === 'bedrock') {
      // Anthropic-native ingress (`/v1/messages`). Bedrock-hosted Anthropic
      // models take the same native path (firehog's per-model gate), so they
      // are served by the Anthropic SDK too — a non-Anthropic Bedrock id
      // (Nova, Llama) has no Anthropic surface and must use the compat path
      // below, which is what an unrecognised provider prefix falls through to.
      if (providerId === 'anthropic' || /(^|\.)anthropic\./.test(modelId) || modelId.startsWith('arn:')) {
        return createAnthropic({
          apiKey: usingByok ? byokKey : '',
          baseURL: `${baseURL}/v1/`,
          headers: { 'anthropic-version': '2023-06-01', ...gatewayHeaders },
        })(qualifiedModel);
      }
    }

    // Everything else goes through the OpenAI-compatible ingress
    // (`/v1/chat/completions`).
    //
    // Note gemini/vertex are deliberately NOT served by the Google SDK here:
    // that SDK speaks `:generateContent`, and the Highflame gateway mounts only
    // OpenAI-shaped and Anthropic-native ingress — there is no Gemini-native
    // handler, so a Google-SDK request would 404.
    return createOpenAICompatible({
      name: `highflame.${providerId}`,
      apiKey: usingByok ? byokKey : '',
      baseURL,
      headers: gatewayHeaders,
      supportsStructuredOutputs: true,
    }).chatModel(qualifiedModel);
  }
}
