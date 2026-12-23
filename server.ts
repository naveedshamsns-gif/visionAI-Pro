import express from 'express';
import { fileURLToPath } from 'url';
import path from 'path';
import { GoogleGenAI } from '@google/genai';
import dotenv from 'dotenv';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;

app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true, limit: '50mb' }));

// Initialize Google GenAI
const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
});

const MODEL_NAME = 'gemini-3.5-flash-lite';
const ALLOWED_MIME_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp', 'image/gif']);

const ANALYSIS_SCHEMA = {
  type: 'object',
  properties: {
    generalDescription: { type: 'string' },
    objectsDetection: { type: 'array', items: { type: 'string' } },
    peopleAndSubject: { type: 'string' },
    colorsAndCombination: {
      type: 'object',
      properties: {
        dominantColors: { type: 'array', items: { type: 'string' } },
        description: { type: 'string' },
      },
      required: ['dominantColors', 'description'],
    },
    backgroundAnalysis: { type: 'string' },
    qualityAssessment: {
      type: 'object',
      properties: {
        score: { type: 'integer' },
        clarity: { type: 'string' },
        lighting: { type: 'string' },
        composition: { type: 'string' },
      },
      required: ['score', 'clarity', 'lighting', 'composition'],
    },
    resolutionAndDimensions: { type: 'string' },
    textDetection: { type: 'string' },
    sceneAndEnvironment: { type: 'string' },
    categoryClassification: { type: 'string' },
    detailedObservations: { type: 'array', items: { type: 'string' } },
    improvementSuggestions: { type: 'array', items: { type: 'string' } },
    promptData: {
      type: 'object',
      properties: {
        generatedPrompt: { type: 'string' },
        negativePrompt: { type: 'string' },
        imageStyle: { type: 'string' },
        lightingDescription: { type: 'string' },
        cameraAndComposition: { type: 'string' },
        aspectRatio: { type: 'string' },
      },
      required: ['generatedPrompt', 'negativePrompt', 'imageStyle', 'lightingDescription', 'cameraAndComposition', 'aspectRatio'],
    },
  },
  required: [
    'generalDescription',
    'objectsDetection',
    'peopleAndSubject',
    'colorsAndCombination',
    'backgroundAnalysis',
    'qualityAssessment',
    'resolutionAndDimensions',
    'textDetection',
    'sceneAndEnvironment',
    'categoryClassification',
    'detailedObservations',
    'improvementSuggestions',
    'promptData',
  ],
};

function parseImagePayload(imageBase64: unknown, mimeType: unknown): { data: string; mimeType: string } | { error: string } {
  if (typeof imageBase64 !== 'string' || !imageBase64.trim()) {
    return { error: 'No image provided. Please upload a valid image.' };
  }

  let detectedMime = typeof mimeType === 'string' ? mimeType.trim().toLowerCase() : '';
  let data = imageBase64.trim();

  const dataUrlMatch = data.match(/^data:([^;]+);base64,(.+)$/s);
  if (dataUrlMatch) {
    if (!detectedMime) {
      detectedMime = dataUrlMatch[1].trim().toLowerCase();
    }
    data = dataUrlMatch[2].replace(/\s+/g, '');
  } else {
    data = data.replace(/\s+/g, '');
  }

  if (detectedMime === 'image/jpg') {
    detectedMime = 'image/jpeg';
  }
  if (!detectedMime) {
    detectedMime = 'image/jpeg';
  }

  if (!ALLOWED_MIME_TYPES.has(detectedMime)) {
    return { error: 'Unsupported image format. Please upload a JPG, JPEG, PNG, or WEBP image.' };
  }

  if (!data || data.length < 16) {
    return { error: 'Uploaded image data is empty or corrupted. Please try another image.' };
  }

  return { data, mimeType: detectedMime };
}

function classifyGeminiError(error: any, fallbackMessage: string): { statusCode: number; userMessage: string } {
  const rawMessage = typeof error?.message === 'string' ? error.message : String(error || '');
  const numericStatus = Number(error?.status ?? error?.statusCode ?? error?.code);
  const upperMsg = rawMessage.toUpperCase();

  if (
    numericStatus === 401 ||
    numericStatus === 403 ||
    upperMsg.includes('API_KEY_INVALID') ||
    upperMsg.includes('PERMISSION_DENIED') ||
    upperMsg.includes('UNAUTHENTICATED') ||
    upperMsg.includes('INVALID API KEY')
  ) {
    return {
      statusCode: numericStatus === 403 ? 403 : 401,
      userMessage: 'Invalid or unauthorized Gemini API key. Please check your key in Settings > Secrets.',
    };
  }

  if (numericStatus === 429 || upperMsg.includes('RESOURCE_EXHAUSTED') || upperMsg.includes('RATE LIMIT')) {
    return {
      statusCode: 429,
      userMessage: 'API rate limit reached. Please wait a moment and try again.',
    };
  }

  if (numericStatus === 404 || upperMsg.includes('NOT_FOUND')) {
    return {
      statusCode: 404,
      userMessage: `The AI vision model (${MODEL_NAME}) was not found or is currently unavailable.`,
    };
  }

  if (numericStatus === 400 || upperMsg.includes('INVALID_ARGUMENT')) {
    return {
      statusCode: 400,
      userMessage: 'The uploaded image could not be processed. Please try a different JPG, PNG, or WEBP image.',
    };
  }

  if (
    upperMsg.includes('FETCH FAILED') ||
    upperMsg.includes('ECONNREFUSED') ||
    upperMsg.includes('ETIMEDOUT') ||
    upperMsg.includes('ENOTFOUND')
  ) {
    return {
      statusCode: 503,
      userMessage: 'Network error while connecting to the AI vision service. Please try again.',
    };
  }

  return { statusCode: 500, userMessage: fallbackMessage };
}

function safeParseJson(rawText: string): any {
  const trimmed = rawText.trim();
  try {
    return JSON.parse(trimmed);
  } catch {
    const fencedMatch = trimmed.match(/```(?:json)?\s*([\s\S]*?)\s*```/i);
    if (fencedMatch) {
      return JSON.parse(fencedMatch[1]);
    }
    const objMatch = trimmed.match(/\{[\s\S]*\}/);
    if (objMatch) {
      return JSON.parse(objMatch[0]);
    }
    throw new Error('Could not parse AI analysis response as JSON.');
  }
}

// API Health check
app.get('/api/health', (req, res) => {
  res.json({
    success: true,
    status: 'ok',
    model: MODEL_NAME,
    configured: Boolean(process.env.GEMINI_API_KEY),
    timestamp: new Date().toISOString(),
  });
});

// Image Analysis Endpoint
app.post('/api/analyze', async (req, res) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      return res.status(401).json({
        success: false,
        error: 'GEMINI_API_KEY is not configured. Please add it in Settings > Secrets.',
      });
    }

    const parsedImage = parseImagePayload(req.body?.imageBase64, req.body?.mimeType);
    if ('error' in parsedImage) {
      return res.status(400).json({ success: false, error: parsedImage.error });
    }

    const prompt = `You are an expert AI Vision Analyst and AI Prompt Engineer. Analyze this image thoroughly and provide:
1. A professional comprehensive report covering 12 aspects (generalDescription, objectsDetection, peopleAndSubject, colorsAndCombination, backgroundAnalysis, qualityAssessment, resolutionAndDimensions, textDetection, sceneAndEnvironment, categoryClassification, detailedObservations, improvementSuggestions).
2. A professional AI image generation prompt payload (promptData) designed to recreate this exact image in popular AI image generators (Midjourney, Stable Diffusion, DALL-E 3). Include:
   - generatedPrompt: highly detailed descriptive prompt covering main subject, appearance, texture, background, environment, composition, camera angle, lighting, color palette, style, details, and quality.
   - negativePrompt: STRICTLY image-specific negative prompt tailored directly to the visual elements of this exact image. Do NOT use generic buzzwords like 'blurry, low quality, ugly, deformed, amateur'. Instead, analyze what specific subjects, textures, shapes, reflections, proportions, or colors in this image might be prone to distortion or artifacts if recreated (e.g., if flowers: unnatural petal counts, distorted symmetry, plastic texture; if car: warped body lines, incorrect wheel perspective, unnatural reflections; if portrait: skin texture smoothing, asymmetrical eyes; if landscape: distorted horizon line, unrealistic sky blending). Never copy the positive prompt into the negative prompt.
   - imageStyle: photography style or artistic style category.
   - lightingDescription: clear description of lighting and atmosphere.
   - cameraAndComposition: framing and perspective details.
   - aspectRatio: recommended aspect ratio (e.g., "16:9", "1:1", "4:3", "9:16").

Respond strictly with valid JSON matching the requested schema.`;

    const interaction = await ai.interactions.create({
      model: MODEL_NAME,
      input: [
        {
          type: 'image',
          mime_type: parsedImage.mimeType,
          data: parsedImage.data,
        },
        {
          type: 'text',
          text: prompt,
        },
      ],
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: ANALYSIS_SCHEMA,
      },
      store: false,
    });

    const textResponse = interaction.output_text;
    if (!textResponse) {
      console.error('Gemini Analysis Empty Output:', { status: interaction.status, steps: interaction.steps?.length });
      return res.status(502).json({
        success: false,
        error: 'The AI service returned an empty analysis. Please try again.',
      });
    }

    const analysisData = safeParseJson(textResponse);
    res.json({ success: true, data: analysisData, model: MODEL_NAME });
  } catch (error: any) {
    console.error('Gemini Analysis Error:', error);
    const { statusCode, userMessage } = classifyGeminiError(
      error,
      'Failed to analyze image with AI. Please try again.'
    );
    res.status(statusCode).json({ success: false, error: userMessage });
  }
});

// AI Image to Prompt Generator Endpoint
app.post('/api/generate-prompt', async (req, res) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      return res.status(401).json({
        success: false,
        error: 'GEMINI_API_KEY is not configured. Please add it in Settings > Secrets.',
      });
    }

    const { imageBase64, mimeType, styleVariant } = req.body ?? {};
    const parsedImage = parseImagePayload(imageBase64, mimeType);
    if ('error' in parsedImage) {
      return res.status(400).json({ success: false, error: parsedImage.error });
    }

    const variantInstruction = styleVariant === 'short'
      ? 'Create a concise, punchy AI image generation prompt (1-2 sentences).'
      : styleVariant === 'cinematic'
      ? 'Create a cinematic, filmic, blockbuster movie style AI image generation prompt with dramatic lighting and color grading.'
      : styleVariant === 'photorealistic'
      ? 'Create an ultra-photorealistic 8K resolution photography prompt with intricate texture details, natural lighting, and DSLR camera specifications.'
      : 'Create a comprehensive, highly detailed professional AI image generation prompt.';

    const prompt = `You are an expert AI Prompt Engineer. Analyze the attached image and generate an AI image-generation prompt package.
${variantInstruction}

CRITICAL INSTRUCTION FOR negativePrompt:
Generate a STRICTLY image-specific negative prompt tailored directly to the visual elements of this exact image. Do NOT use generic buzzwords like 'blurry, low quality, ugly, deformed, amateur'. Instead, analyze what specific subjects, textures, shapes, reflections, proportions, or colors in this image might be prone to distortion or artifacts if recreated (e.g., if flowers: unnatural petal counts, distorted symmetry, plastic texture; if car: warped body lines, incorrect wheel perspective, unnatural reflections; if portrait: skin texture smoothing, asymmetrical eyes; if landscape: distorted horizon line, unrealistic sky blending). Never copy the positive prompt into the negative prompt.

Respond strictly in valid JSON format matching this schema:
{
  "generatedPrompt": "string",
  "negativePrompt": "string",
  "imageStyle": "string",
  "lightingDescription": "string",
  "cameraAndComposition": "string",
  "aspectRatio": "string"
}`;

    const interaction = await ai.interactions.create({
      model: MODEL_NAME,
      input: [
        {
          type: 'image',
          mime_type: parsedImage.mimeType,
          data: parsedImage.data,
        },
        {
          type: 'text',
          text: prompt,
        },
      ],
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: {
          type: 'object',
          properties: {
            generatedPrompt: { type: 'string' },
            negativePrompt: { type: 'string' },
            imageStyle: { type: 'string' },
            lightingDescription: { type: 'string' },
            cameraAndComposition: { type: 'string' },
            aspectRatio: { type: 'string' },
          },
          required: ['generatedPrompt', 'negativePrompt', 'imageStyle', 'lightingDescription', 'cameraAndComposition', 'aspectRatio'],
        },
      },
      store: false,
    });

    const textResponse = interaction.output_text;
    if (!textResponse) {
      return res.status(502).json({ success: false, error: 'Failed to generate prompt.' });
    }

    const promptData = safeParseJson(textResponse);
    res.json({ success: true, promptData });
  } catch (error: any) {
    console.error('Prompt Generation Error:', error);
    const { statusCode, userMessage } = classifyGeminiError(error, 'Failed to generate AI prompt.');
    res.status(statusCode).json({ success: false, error: userMessage });
  }
});

// AI Chat about Image Endpoint
app.post('/api/chat', async (req, res) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      return res.status(401).json({
        success: false,
        error: 'GEMINI_API_KEY is not configured. Please add it in Settings > Secrets.',
      });
    }

    const { imageBase64, mimeType, question } = req.body ?? {};
    if (typeof question !== 'string' || !question.trim()) {
      return res.status(400).json({ success: false, error: 'Please enter a question about the image.' });
    }

    const parsedImage = parseImagePayload(imageBase64, mimeType);
    if ('error' in parsedImage) {
      return res.status(400).json({ success: false, error: parsedImage.error });
    }

    const interaction = await ai.interactions.create({
      model: MODEL_NAME,
      system_instruction:
        'You are VisionAI Pro Assistant, an expert vision AI. Answer the user accurately, helpfully, and concisely based strictly on what is visible in the attached image.',
      input: [
        {
          type: 'image',
          mime_type: parsedImage.mimeType,
          data: parsedImage.data,
        },
        {
          type: 'text',
          text: question.trim(),
        },
      ],
      store: false,
    });

    const answer = interaction.output_text || "I couldn't generate an answer for this image.";
    res.json({ success: true, answer, model: MODEL_NAME });
  } catch (error: any) {
    console.error('Gemini Chat Error:', error);
    const { statusCode, userMessage } = classifyGeminiError(
      error,
      'Failed to process AI chat query. Please try again.'
    );
    res.status(statusCode).json({ success: false, error: userMessage });
  }
});

// Return JSON 404 for unknown /api routes instead of falling through to SPA HTML
app.use('/api', (req, res) => {
  res.status(404).json({ success: false, error: `API endpoint not found: ${req.method} ${req.originalUrl}` });
});

// Global JSON error handler for Express (e.g. body-parser errors or oversized payloads)
app.use((err: any, req: express.Request, res: express.Response, next: express.NextFunction) => {
  if (res.headersSent) {
    return next(err);
  }
  console.error('Express Error:', err);
  if (err?.type === 'entity.too.large') {
    return res.status(413).json({
      success: false,
      error: 'Uploaded image is too large to process. Please upload a smaller image (under 20MB).',
    });
  }
  if (err?.type === 'entity.parse.failed') {
    return res.status(400).json({
      success: false,
      error: 'Invalid request payload sent to the server.',
    });
  }
  res.status(err?.status || 500).json({
    success: false,
    error: 'An unexpected server error occurred. Please try again.',
  });
});

// Setup Vite middleware in development
async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(path.join(__dirname, 'dist')));
    app.get('*', (req, res) => {
      res.sendFile(path.join(__dirname, 'dist', 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://localhost:${PORT} (model: ${MODEL_NAME})`);
  });
}

startServer();
