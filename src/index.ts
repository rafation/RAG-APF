import express from "express";
import OpenAI from "openai";
import fs from "fs";
import path from "path";
import dotenv from "dotenv";
import * as pdfjs from "pdfjs-dist/legacy/build/pdf.mjs";

dotenv.config();

const app = express();
app.use(express.json());

const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

if (!process.env.OPENAI_API_KEY) {
  throw new Error("OPENAI_API_KEY não definida");
}

const DOCS_PATH = "C:\\Users\\rafa_\\Desktop\\RAG\\docs";

type DocChunk = {
  content: string;
  embedding: number[];
  source: string;
};

function cosine(a: number[], b: number[]): number {
  if (!a?.length || !b?.length) return 0;
  if (a.length !== b.length) return 0;

  let dot = 0;
  let magA = 0;
  let magB = 0;

  for (let i = 0; i < a.length; i++) {
    const av = a[i] ?? 0;
    const bv = b[i] ?? 0;

    dot += av * bv;
    magA += av * av;
    magB += bv * bv;
  }

  if (magA === 0 || magB === 0) return 0;

  return dot / (Math.sqrt(magA) * Math.sqrt(magB));
}

async function extractPdf(buffer: Buffer): Promise<string> {
  const data = new Uint8Array(buffer);
  const pdf = await pdfjs.getDocument({ data }).promise;

  let text = "";

  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    text += content.items.map((it: any) => it.str).join(" ") + "\n";
  }

  return text.replace(/\s+/g, " ").trim();
}

function chunk(text: string): string[] {
  const words = text.split(" ");
  const chunks: string[] = [];

  const size = 200;
  const overlap = 40;

  for (let i = 0; i < words.length; i += size - overlap) {
    const part = words.slice(i, i + size).join(" ");
    if (part.length > 50) chunks.push(part);
  }

  return chunks;
}

let db: DocChunk[] = [];

async function buildDB() {
  const files = fs.readdirSync(DOCS_PATH).filter((f) => f.endsWith(".pdf"));

  for (const file of files) {
    const buffer = fs.readFileSync(path.join(DOCS_PATH, file));
    const text = await extractPdf(buffer);
    const chunks = chunk(text);

    const emb = await openai.embeddings.create({
      model: "text-embedding-3-small",
      input: chunks,
    });

    emb.data.forEach((e, i) => {
      if (!chunks[i]) return;

      db.push({
        content: chunks[i],
        embedding: e.embedding,
        source: file,
      });
    });
  }
}

app.post("/query", async (req, res) => {
  try {
    const question: string = req.body?.question;

    if (!question) {
      return res.status(400).json({ error: "question obrigatória" });
    }

    if (!db.length) {
      return res.status(503).json({ error: "DB vazio" });
    }

    const qEmb = await openai.embeddings.create({
      model: "text-embedding-3-small",
      input: question,
    });

    const queryVector = qEmb.data?.[0]?.embedding;

    if (!queryVector?.length) {
      return res.status(500).json({ error: "embedding inválido" });
    }

    const scores = db
      .map((doc) => ({
        ...doc,
        score: cosine(queryVector, doc.embedding),
      }))
      .sort((a, b) => b.score - a.score);

    console.log(
      scores.slice(0, 5).map((s) => ({
        score: s.score.toFixed(4),
        preview: s.content.slice(0, 80),
      })),
    );

    const THRESHOLD = 0.22;

    const topDocs = scores.slice(0, 3).filter((d) => d.score >= THRESHOLD);

    if (!topDocs.length) {
      return res.status(404).json({
        answer: "NÃO ENCONTRADO.",
        sources: [],
        topScore: scores[0]?.score ?? 0,
      });
    }

    const context = topDocs
      .map((d) => `[FONTE: ${d.source}]\n${d.content}`)
      .join("\n\n");

    const completion = await openai.chat.completions.create({
      model: "gpt-4o-mini",
      messages: [
        {
          role: "system",
          content: "Você responde apenas com base no documento fornecido.",
        },
        {
          role: "user",
          content: `Contexto:\n${context}\n\nPergunta: ${question}`,
        },
      ],
    });

    return res.json({
      answer: completion.choices?.[0]?.message?.content,
      sources: topDocs.map((d) => d.source),
      topScore: scores[0]?.score ?? 0,
    });
  } catch (err) {
    console.error(err);
    return res.status(500).json({ error: "erro interno" });
  }
});

app.listen(3000, async () => {
  await buildDB();
  console.log("RAG pronto");
});
