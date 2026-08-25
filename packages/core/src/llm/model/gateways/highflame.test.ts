import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import { HighflameGateway } from './highflame';

const ENV_KEYS = ['HIGHFLAME_API_KEY', 'HIGHFLAME_GATEWAY_URL', 'HIGHFLAME_PROJECT_ID', 'HIGHFLAME_PROVIDER_KEY'];

describe('HighflameGateway', () => {
  let gateway: HighflameGateway;
  let saved: Record<string, string | undefined>;

  beforeEach(() => {
    saved = {};
    for (const k of ENV_KEYS) {
      saved[k] = process.env[k];
      delete process.env[k];
    }
    gateway = new HighflameGateway();
  });

  afterEach(() => {
    for (const k of ENV_KEYS) {
      if (saved[k] === undefined) delete process.env[k];
      else process.env[k] = saved[k];
    }
  });

  describe('identity', () => {
    it('uses a stable gateway id and name', () => {
      expect(gateway.id).toBe('highflame');
      expect(gateway.name).toBe('Highflame AI Gateway');
    });

    it('does not leak credentials through span serialization', () => {
      process.env.HIGHFLAME_API_KEY = 'zid_sk_secret';
      const serialized = JSON.stringify(gateway.serializeForSpan());
      expect(serialized).not.toContain('zid_sk_secret');
    });
  });

  describe('fetchProviders', () => {
    it('returns a single provider keyed by the gateway id', async () => {
      const providers = await gateway.fetchProviders();
      expect(Object.keys(providers)).toEqual(['highflame']);
    });

    it('authenticates on x-highflame-apikey, not Authorization', async () => {
      const providers = await gateway.fetchProviders();
      // The whole point: Authorization is reserved for the caller's upstream
      // BYOK provider key, which the gateway forwards untouched.
      expect(providers['highflame']!.apiKeyHeader).toBe('x-highflame-apikey');
      expect(providers['highflame']!.apiKeyHeader).not.toBe('Authorization');
    });

    it('declares the api key env var', async () => {
      const providers = await gateway.fetchProviders();
      expect(providers['highflame']!.apiKeyEnvVar).toBe('HIGHFLAME_API_KEY');
    });

    it('prefixes every model with its upstream provider', async () => {
      const providers = await gateway.fetchProviders();
      const models = providers['highflame']!.models;

      expect(models.length).toBeGreaterThan(0);
      for (const m of models) {
        expect(m).toMatch(/^[a-z0-9_]+\/.+/);
      }
      expect(models).toContain('anthropic/claude-opus-5');
    });

    it('does not require network access', async () => {
      // The catalog is static pending firehog#518 (GET /v1/models always
      // routes to OpenAI), so fetchProviders must not call fetch at all.
      const originalFetch = global.fetch;
      global.fetch = (() => {
        throw new Error('fetchProviders must not perform network I/O');
      }) as any;

      try {
        await expect(gateway.fetchProviders()).resolves.toBeDefined();
      } finally {
        global.fetch = originalFetch;
      }
    });
  });

  describe('buildUrl', () => {
    it('defaults to the SaaS gateway', async () => {
      await expect(gateway.buildUrl('openai/gpt-5.3')).resolves.toBe('https://api.highflame.ai/v1/ai-gateway/llm');
    });

    it('honours HIGHFLAME_GATEWAY_URL for self-hosted and local stacks', async () => {
      process.env.HIGHFLAME_GATEWAY_URL = 'http://localhost:8090/llm';
      await expect(gateway.buildUrl('openai/gpt-5.3')).resolves.toBe('http://localhost:8090/llm');
    });

    it('strips trailing slashes so the SDK path is not doubled', async () => {
      // A base ending in / would yield //v1/chat/completions.
      process.env.HIGHFLAME_GATEWAY_URL = 'http://localhost:8090/llm///';
      await expect(gateway.buildUrl('openai/gpt-5.3')).resolves.toBe('http://localhost:8090/llm');
    });

    it('appends the project id when scoping to a sub-tenant project', async () => {
      process.env.HIGHFLAME_GATEWAY_URL = 'http://localhost:8090/llm';
      process.env.HIGHFLAME_PROJECT_ID = 'proj_123';
      await expect(gateway.buildUrl('openai/gpt-5.3')).resolves.toBe('http://localhost:8090/llm/proj_123');
    });
  });

  describe('getApiKey', () => {
    it('returns the configured gateway credential', async () => {
      process.env.HIGHFLAME_API_KEY = 'zid_sk_abc';
      await expect(gateway.getApiKey('openai/gpt-5.3')).resolves.toBe('zid_sk_abc');
    });

    it('throws a named error when the credential is missing', async () => {
      await expect(gateway.getApiKey('openai/gpt-5.3')).rejects.toThrow(/HIGHFLAME_API_KEY/);
    });
  });

  describe('resolveAuth', () => {
    const request = {
      gatewayId: 'highflame',
      providerId: 'openai',
      modelId: 'gpt-5.3',
      routerId: 'highflame/openai/gpt-5.3',
    };

    it('puts the gateway credential on the Highflame header', async () => {
      process.env.HIGHFLAME_API_KEY = 'zid_sk_abc';
      const auth = await gateway.resolveAuth(request);
      expect(auth.headers).toEqual({ 'x-highflame-apikey': 'zid_sk_abc' });
    });

    it('omits apiKey entirely when no BYOK key is configured', async () => {
      process.env.HIGHFLAME_API_KEY = 'zid_sk_abc';
      const auth = await gateway.resolveAuth(request);
      // If the Highflame credential leaked into apiKey, the AI SDK would send
      // it as `Authorization: Bearer`, which the gateway forwards to the model
      // provider as if it were a provider key.
      expect(auth.apiKey).toBeUndefined();
    });

    it('returns the BYOK provider key as apiKey when one is configured', async () => {
      process.env.HIGHFLAME_API_KEY = 'zid_sk_abc';
      process.env.HIGHFLAME_PROVIDER_KEY = 'sk-provider-own';
      const auth = await gateway.resolveAuth(request);
      expect(auth.apiKey).toBe('sk-provider-own');
      expect(auth.headers?.['x-highflame-apikey']).toBe('zid_sk_abc');
    });

    it('never puts the gateway credential in apiKey even alongside BYOK', async () => {
      process.env.HIGHFLAME_API_KEY = 'zid_sk_abc';
      process.env.HIGHFLAME_PROVIDER_KEY = 'sk-provider-own';
      const auth = await gateway.resolveAuth(request);
      expect(auth.apiKey).not.toBe('zid_sk_abc');
    });
  });

  describe('resolveLanguageModel', () => {
    beforeEach(() => {
      process.env.HIGHFLAME_API_KEY = 'zid_sk_abc';
      process.env.HIGHFLAME_GATEWAY_URL = 'http://localhost:8090/llm';
    });

    it('keeps the provider in the model id, since the gateway routes on provider/model', async () => {
      const model = await gateway.resolveLanguageModel({
        modelId: 'gpt-5.3',
        providerId: 'openai',
        apiKey: 'zid_sk_abc',
      });

      expect(model.modelId).toBe('openai/gpt-5.3');
    });

    it('serves anthropic over the native ingress', async () => {
      const model = await gateway.resolveLanguageModel({
        modelId: 'claude-opus-5',
        providerId: 'anthropic',
        apiKey: 'zid_sk_abc',
      });

      expect(model.modelId).toBe('anthropic/claude-opus-5');
      expect(model.provider).toMatch(/anthropic/);
    });

    it('serves Anthropic-family Bedrock ids over the native ingress', async () => {
      const model = await gateway.resolveLanguageModel({
        modelId: 'us.anthropic.claude-sonnet-5',
        providerId: 'bedrock',
        apiKey: 'zid_sk_abc',
      });

      expect(model.provider).toMatch(/anthropic/);
    });

    it('serves non-Anthropic Bedrock ids over the compatible ingress', async () => {
      // Nova has no Anthropic surface, so the native path would be wrong.
      const model = await gateway.resolveLanguageModel({
        modelId: 'amazon.nova-pro',
        providerId: 'bedrock',
        apiKey: 'zid_sk_abc',
      });

      expect(model.provider).not.toMatch(/^anthropic/);
    });

    it('serves gemini over the OpenAI-compatible ingress, not the Google SDK', async () => {
      // The gateway mounts no Gemini-native `:generateContent` handler, so a
      // Google-SDK request would 404.
      const model = await gateway.resolveLanguageModel({
        modelId: 'gemini-3.1-pro',
        providerId: 'gemini',
        apiKey: 'zid_sk_abc',
      });

      expect(model.provider).not.toMatch(/google/);
      expect(model.modelId).toBe('gemini/gemini-3.1-pro');
    });
  });

  // Regression cover for the two gateway-auth bugs upstream has already had:
  //  - mastra#21780: caller headers overrode the gateway credential because the
  //    internal header was added BEFORE the caller spread.
  //  - mastra#21264: resolveAuth returning `{headers: {}}` counted as authenticated.
  // Both are about header handling, which is exactly how this gateway
  // authenticates, so they are asserted rather than assumed.
  describe('outgoing request headers', () => {
    beforeEach(() => {
      process.env.HIGHFLAME_API_KEY = 'zid_sk_gateway';
      process.env.HIGHFLAME_GATEWAY_URL = 'http://localhost:8090/llm';
    });

    /** Drive one request and capture what actually reached the wire. */
    async function capture(
      model: any,
    ): Promise<{ url: string; headers: Record<string, string> }> {
      const originalFetch = global.fetch;
      let seen: { url: string; headers: Record<string, string> } | undefined;

      global.fetch = (async (input: any, init?: any) => {
        const headers: Record<string, string> = {};
        new Headers(init?.headers ?? {}).forEach((v, k) => {
          headers[k.toLowerCase()] = v;
        });
        seen = { url: String(input), headers };
        // Enough of a body that the SDK does not throw before we read headers.
        return new Response(
          JSON.stringify({
            id: 'x',
            object: 'chat.completion',
            created: 0,
            model: 'm',
            choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
            usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      }) as any;

      try {
        await model.doGenerate({
          prompt: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }],
        });
      } catch {
        // Response-shape mismatches across SDK versions are irrelevant here —
        // the assertion target is the REQUEST.
      } finally {
        global.fetch = originalFetch;
      }

      if (!seen) throw new Error('no request was made');

      return seen;
    }

    it('sends the gateway credential on x-highflame-apikey', async () => {
      const model = await gateway.resolveLanguageModel({
        modelId: 'gpt-5.3',
        providerId: 'openai',
        apiKey: 'zid_sk_gateway',
      });

      const { headers } = await capture(model);
      expect(headers['x-highflame-apikey']).toBe('zid_sk_gateway');
    });

    it('never puts the gateway credential in Authorization', async () => {
      // The gateway forwards Authorization to the model provider, so a
      // Highflame key there would be shipped to OpenAI/Anthropic.
      const model = await gateway.resolveLanguageModel({
        modelId: 'gpt-5.3',
        providerId: 'openai',
        apiKey: 'zid_sk_gateway',
      });

      const { headers } = await capture(model);
      expect(headers['authorization'] ?? '').not.toContain('zid_sk_gateway');
    });

    it('puts a BYOK provider key on Authorization, alongside the gateway header', async () => {
      process.env.HIGHFLAME_PROVIDER_KEY = 'sk-provider-own';

      const model = await gateway.resolveLanguageModel({
        modelId: 'gpt-5.3',
        providerId: 'openai',
        apiKey: 'sk-provider-own',
      });

      const { headers } = await capture(model);
      expect(headers['authorization']).toContain('sk-provider-own');
      expect(headers['x-highflame-apikey']).toBe('zid_sk_gateway');
    });

    it('does not let a caller-supplied header override the gateway credential (mastra#21780)', async () => {
      const model = await gateway.resolveLanguageModel({
        modelId: 'gpt-5.3',
        providerId: 'openai',
        apiKey: 'zid_sk_gateway',
        headers: { 'x-highflame-apikey': 'attacker-supplied' },
      });

      const { headers } = await capture(model);
      expect(headers['x-highflame-apikey']).toBe('zid_sk_gateway');
    });

    it('targets the OpenAI-compatible chat path on the configured base URL', async () => {
      const model = await gateway.resolveLanguageModel({
        modelId: 'gpt-5.3',
        providerId: 'openai',
        apiKey: 'zid_sk_gateway',
      });

      const { url } = await capture(model);
      // No doubled /v1 — the SDK appends its own path to the base.
      expect(url).toBe('http://localhost:8090/llm/chat/completions');
    });
  });
});
