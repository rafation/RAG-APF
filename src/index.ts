import express from "express";
import Anthropic from "@anthropic-ai/sdk";
import fs from "fs";
import path from "path";
import dotenv from "dotenv";
import * as pdfjs from "pdfjs-dist/legacy/build/pdf.mjs";

dotenv.config();

import { parseCommand } from "./skills/parse-command.js";
import { getAvailableSkills, loadSkill } from "./skills/load-skill.js";
import { buildPrompt } from "./skills/build-prompt.js";

const app = express();
app.use(express.json());

const anthropic = new Anthropic({
  apiKey: process.env.ANTHROPIC_API_KEY,
});

if (!process.env.ANTHROPIC_API_KEY) {
  throw new Error("ANTHROPIC_API_KEY não definida");
}

const DOCS_PATH = "C:\\Users\\rafa_\\Desktop\\RAG\\docs";

type DocumentChunk = {
  content: string;
  embedding: number[];
  source: string;
};

function generateSimpleEmbedding(text: string): number[] {
  const embeddingVector = new Array(300).fill(0);

  const words = text.toLowerCase().split(/\W+/);

  for (const word of words) {
    let hashAccumulator = 0;
    for (let charIndex = 0; charIndex < word.length; charIndex++) {
      hashAccumulator =
        (hashAccumulator * 31 + word.charCodeAt(charIndex)) % 300;
    }
    embeddingVector[hashAccumulator] += 1;
  }

  return embeddingVector;
}

function calculateCosineSimilarity(
  vectorA: number[],
  vectorB: number[],
): number {
  if (!vectorA?.length || !vectorB?.length) return 0;
  if (vectorA.length !== vectorB.length) return 0;

  let dotProduct = 0;
  let magnitudeA = 0;
  let magnitudeB = 0;

  for (let index = 0; index < vectorA.length; index++) {
    const valueA = vectorA[index] ?? 0;
    const valueB = vectorB[index] ?? 0;

    dotProduct += valueA * valueB;
    magnitudeA += valueA * valueA;
    magnitudeB += valueB * valueB;
  }

  if (magnitudeA === 0 || magnitudeB === 0) return 0;

  return dotProduct / (Math.sqrt(magnitudeA) * Math.sqrt(magnitudeB));
}

async function extractPdfText(pdfBuffer: Buffer): Promise<string> {
  const pdfData = new Uint8Array(pdfBuffer);
  const pdfDocument = await pdfjs.getDocument({ data: pdfData }).promise;

  let extractedText = "";

  for (let pageIndex = 1; pageIndex <= pdfDocument.numPages; pageIndex++) {
    const page = await pdfDocument.getPage(pageIndex);
    const textContent = await page.getTextContent();

    extractedText +=
      textContent.items.map((item: any) => item.str).join(" ") + "\n";
  }

  return extractedText.replace(/\s+/g, " ").trim();
}

function splitTextIntoChunks(fullText: string): string[] {
  const words = fullText.split(" ");
  const textChunks: string[] = [];

  const chunkSize = 200;
  const overlapSize = 40;

  for (
    let wordIndex = 0;
    wordIndex < words.length;
    wordIndex += chunkSize - overlapSize
  ) {
    const chunkText = words.slice(wordIndex, wordIndex + chunkSize).join(" ");
    if (chunkText.length > 50) textChunks.push(chunkText);
  }

  return textChunks;
}

let documentDatabase: DocumentChunk[] = [];

async function buildDocumentDatabase() {
  const pdfFiles = fs
    .readdirSync(DOCS_PATH)
    .filter((fileName) => fileName.endsWith(".pdf"));

  for (const pdfFileName of pdfFiles) {
    const fileBuffer = fs.readFileSync(path.join(DOCS_PATH, pdfFileName));
    const extractedText = await extractPdfText(fileBuffer);
    const textChunks = splitTextIntoChunks(extractedText);

    textChunks.forEach((chunkText) => {
      documentDatabase.push({
        content: chunkText,
        embedding: generateSimpleEmbedding(chunkText),
        source: pdfFileName,
      });
    });
  }
}

app.post("/query", async (request, response) => {
  try {
    const userQuestion: string = request.body?.question;

    if (!userQuestion) {
      return response.status(400).json({ error: "question obrigatória" });
    }

    if (!documentDatabase.length) {
      return response.status(503).json({ error: "DB vazio" });
    }

    const queryEmbedding = generateSimpleEmbedding(userQuestion);

    const scoredDocuments = documentDatabase
      .map((documentChunk) => ({
        ...documentChunk,
        score: calculateCosineSimilarity(
          queryEmbedding,
          documentChunk.embedding,
        ),
      }))
      .sort((docA, docB) => docB.score - docA.score);

    const similarityThreshold = 0.22;

    const relevantDocuments = scoredDocuments
      .slice(0, 3)
      .filter((documentChunk) => documentChunk.score >= similarityThreshold);

    if (!relevantDocuments.length) {
      return response.status(404).json({
        answer: "NÃO ENCONTRADO.",
        sources: [],
        topScore: scoredDocuments[0]?.score ?? 0,
      });
    }

    const ragContext = relevantDocuments
      .map(
        (documentChunk) =>
          `[FONTE: ${documentChunk.source}]\n${documentChunk.content}`,
      )
      .join("\n\n");

    const parsedCommand = parseCommand(userQuestion);

    let finalPrompt = "";

    if (parsedCommand?.skill) {
      const loadedSkill = loadSkill(parsedCommand.skill);

      if (loadedSkill) {
        finalPrompt = buildPrompt(
          loadedSkill.content,
          ragContext,
          userQuestion,
          parsedCommand.args,
        );
      } else {
        const availableSkills = getAvailableSkills();
        const skillsInfo =
          availableSkills.length > 0
            ? `Skills disponíveis: ${availableSkills.join(", ")}`
            : "Nenhuma skill disponível no momento.";

        finalPrompt = `A skill "${parsedCommand.skill}" não foi encontrada.
${skillsInfo}

Mesmo assim, responda baseado apenas no contexto abaixo:

${ragContext}

Pergunta: ${userQuestion}`;
      }
    } else {
      finalPrompt = `Responda baseado apenas no contexto abaixo:

${ragContext}

Pergunta: ${userQuestion}`;
    }

    const claudeResponse = await anthropic.messages.create({
      model: "claude-haiku-4-5-20251001",
      max_tokens: 1000,
      messages: [{ role: "user", content: finalPrompt }],
    });

    const finalAnswer =
      claudeResponse.content
        .filter((contentBlock: any) => contentBlock.type === "text")
        .map((contentBlock: any) => contentBlock.text)
        .join("\n") || "";

    return response.json({
      answer: finalAnswer,
      sources: relevantDocuments.map((documentChunk) => documentChunk.source),
      topScore: scoredDocuments[0]?.score ?? 0,
    });
  } catch (error) {
    console.error(error);
    return response.status(500).json({ error: "erro interno" });
  }
});

app.listen(3000, async () => {
  await buildDocumentDatabase();
  console.log("RAG com Claude + Skills pronto");
});
