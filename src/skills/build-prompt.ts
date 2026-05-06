export function buildPrompt(
  skillContent: string,
  context: string,
  question: string,
  args?: string,
) {
  return `
        ${skillContent}

        ---

        CONTEXTO (RAG):
        ${context}

        ---

        INPUT DO USUÁRIO:
        ${question}

        ---

        ARGS:
        ${args ?? "nenhum"}

        ---

        Siga rigorosamente a skill acima.
    `;
}
