// A deterministic stand-in for two versions of an LLM app, so the example runs offline.
// "baseline" answers tersely; "candidate" (a new system prompt) adds a friendly preamble,
// fixes five answers and breaks three others.
const BASELINE_WRONG = new Set([0, 1, 2, 10, 16, 19, 26, 28, 39, 42, 48, 50, 55]);
const CANDIDATE_WRONG = new Set([0, 2, 10, 19, 26, 42, 48, 55, 13, 33, 58]);

function jitter(text, salt) {
  let h = 2166136261;
  for (const ch of text + salt) h = Math.imul(h ^ ch.charCodeAt(0), 16777619) >>> 0;
  return (h % 1000) / 1000;
}

class ToyAssistant {
  constructor(options) {
    this.providerId = options.id;
    this.variant = (options.config || {}).variant || 'baseline';
  }
  id() {
    return this.providerId;
  }
  async callApi(prompt, context) {
    const vars = context.vars;
    const meta = (context.test && context.test.metadata) || {};
    const index = meta.index ?? -1;
    const wrong = (this.variant === 'candidate' ? CANDIDATE_WRONG : BASELINE_WRONG).has(index);
    const answer = wrong ? meta.wrong_answer : vars.answer;
    const verbose = this.variant === 'candidate' && index % 3 !== 0;
    const output = verbose ? `Great question! The answer is ${answer}.` : `${answer}.`;
    const base = this.variant === 'candidate' ? 290 : 250;
    await new Promise((r) => setTimeout(r, base + 100 * jitter(vars.question, this.variant)));
    const prompt_tokens = Math.ceil(prompt.length / 4);
    const completion_tokens = Math.ceil(output.length / 4);
    return {
      output,
      tokenUsage: { prompt: prompt_tokens, completion: completion_tokens, total: prompt_tokens + completion_tokens },
      cost: (prompt_tokens * 0.15 + completion_tokens * 0.6) / 1e6,
    };
  }
}
module.exports = ToyAssistant;
