// src/pages/ChatPage.tsx
import { useState, useRef, useEffect, useCallback } from "react";
import type { ChangeEvent, KeyboardEvent, ReactNode } from "react";
import { useNavigate, useLocation } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import {
  ArrowLeft,
  ArrowDown,
  ArrowsClockwise,
  Check,
  ClockCounterClockwise,
  Copy,
  Image as ImageIcon,
  Microphone,
  MicrophoneSlash,
  PaperPlaneRight,
  Plus,
  Robot,
  SpeakerHigh,
  SpeakerSlash,
  Stop,
  Translate,
  WifiX,
  WifiHigh,
  X,
} from "phosphor-react";
import { useTranslation } from "react-i18next";
import { useAppStore } from "../store/appStore";
import {
  chatService,
  diseaseService,
  historyService,
  languageService,
} from "../api/services";
import type { ChatHistoryTurn, HistoryResponse } from "../api/types";
import { ApiError } from "../api/client";
import {
  cachePack,
  findOfflineAnswer,
  readCachedPack,
} from "../utils/offlineAnswers";

// ─── Types ────────────────────────────────────────────────────────────────────

interface Message {
  id: string;
  text: string;
  sender: "user" | "bot";
  timestamp: Date;
  quickReplies?: string[];
  isLoading?: boolean;
  imageUrl?: string;
  isError?: boolean;
}

interface LanguageOption {
  code: string;
  label: string;
  nativeLabel: string;
}

type SavedChat = HistoryResponse["entries"][number];

// ─── Constants ────────────────────────────────────────────────────────────────

const LANGUAGES: LanguageOption[] = [
  { code: "en", label: "English", nativeLabel: "English" },
  { code: "hi", label: "Hindi", nativeLabel: "हिंदी" },
  { code: "kn", label: "Kannada", nativeLabel: "ಕನ್ನಡ" },
  { code: "te", label: "Telugu", nativeLabel: "తెలుగు" },
  { code: "ta", label: "Tamil", nativeLabel: "தமிழ்" },
  { code: "mr", label: "Marathi", nativeLabel: "मराठी" },
];

const WELCOME_QUICK_REPLIES: Record<string, string[]> = {
  en: [
    "What crops to grow?",
    "Check wheat price",
    "Disease in my tomato",
    "Weather this week",
    "Am I eligible for PM-KISAN?",
  ],
  hi: ["कौन सी फसल उगाएं?", "गेहूं का भाव", "टमाटर में रोग", "इस हफ्ते मौसम"],
  kn: ["ಯಾವ ಬೆಳೆ ಬೆಳೆಯಬೇಕು?", "ಗೋಧಿ ಬೆಲೆ", "ಟೊಮ್ಯಾಟೊ ರೋಗ", "ಈ ವಾರ ಹವಾಮಾನ"],
  te: ["ఏ పంట వేయాలి?", "గోధుమ ధర", "టమాటో వ్యాధి", "ఈ వారం వాతావరణం"],
  ta: ["என்ன பயிர் வளர்க்கலாம்?", "கோதுமை விலை", "தக்காளி நோய்", "இந்த வார வானிலை"],
  mr: ["कोणते पीक घ्यावे?", "गव्हाचा भाव", "टोमॅटोचा रोग", "या आठवड्याचे हवामान"],
};

const QUICK_REPLIES_BY_CONTEXT: Record<string, Record<string, string[]>> = {
  price: {
    en: ["Check another crop", "When to sell?", "Weather this week"],
    hi: ["दूसरी फसल चेक करें", "कब बेचें?", "इस हफ्ते मौसम"],
    kn: ["ಇನ್ನೊಂದು ಬೆಳೆ ತಪಾಸಣೆ", "ಯಾವಾಗ ಮಾರಾಟ ಮಾಡಬೇಕು?", "ಈ ವಾರ ಹವಾಮಾನ"],
    te: ["మరో పంట తనిఖీ", "ఎప్పుడు అమ్మాలి?", "ఈ వారం వాతావరణం"],
    ta: ["வேறு பயிர் சரிபார்க்க", "எப்போது விற்கலாம்?", "இந்த வார வானிலை"],
    mr: ["दुसरे पीक तपासा", "केव्हा विकायचे?", "या आठवड्याचे हवामान"],
  },
  disease: {
    en: ["What treatment?", "How to prevent?", "Contact KVK"],
    hi: ["क्या उपचार?", "कैसे रोकें?", "KVK से संपर्क"],
    kn: ["ಏನು ಚಿಕಿತ್ಸೆ?", "ಹೇಗೆ ತಡೆಯಬೇಕು?", "KVK ಸಂಪರ್ಕ"],
    te: ["ఏం చికిత్స?", "ఎలా నివారించాలి?", "KVK సంప్రదించండి"],
    ta: ["என்ன சிகிச்சை?", "எப்படி தடுக்கலாம்?", "KVK தொடர்பு"],
    mr: ["काय उपचार?", "कसे रोखायचे?", "KVK शी संपर्क"],
  },
  weather: {
    en: ["Should I irrigate today?", "Spray tomorrow?", "Harvest timing"],
    hi: ["आज सिंचाई करूं?", "कल स्प्रे करें?", "कटाई का समय"],
    kn: ["ಇಂದು ನೀರಾವರಿ ಮಾಡಬೇಕೇ?", "ನಾಳೆ ಸ್ಪ್ರೇ?", "ಕಟಾವು ಸಮಯ"],
    te: ["ఈరోజు నీళ్ళు పెట్టాలా?", "రేపు స్ప్రే చేయాలా?", "కోత సమయం"],
    ta: ["இன்று நீர்ப்பாசனம் செய்யலாமா?", "நாளை தெளிக்கலாமா?", "அறுவடை நேரம்"],
    mr: ["आज सिंचन करावे का?", "उद्या फवारणी?", "कापणीची वेळ"],
  },
  scheme: {
    en: ["What documents needed?", "Other schemes", "Check wheat price"],
    hi: ["कौन से दस्तावेज़?", "अन्य योजनाएं", "गेहूं का भाव"],
    kn: ["ಯಾವ ದಾಖಲೆಗಳು?", "ಇತರ ಯೋಜನೆಗಳು", "ಗೋಧಿ ಬೆಲೆ"],
    te: ["ఏ పత్రాలు?", "ఇతర పథకాలు", "గోధుమ ధర"],
    ta: ["என்ன ஆவணங்கள்?", "மற்ற திட்டங்கள்", "கோதுமை விலை"],
    mr: ["कोणती कागदपत्रे?", "इतर योजना", "गव्हाचा भाव"],
  },
};

/**
 * Chips show a short label; they send the full question behind it. Untranslated
 * labels ("Check another crop") are read as no question at all by the server.
 */
const QUICK_REPLY_QUERIES: Record<string, string> = {
  // Welcome chips
  "What crops to grow?": "Which crops should I grow this season?",
  "कौन सी फसल उगाएं?": "Which crops should I grow this season?",
  "ಯಾವ ಬೆಳೆ ಬೆಳೆಯಬೇಕು?": "Which crops should I grow this season?",
  "ఏ పంట వేయాలి?": "Which crops should I grow this season?",
  "என்ன பயிர் வளர்க்கலாம்?": "Which crops should I grow this season?",
  "कोणते पीक घ्यावे?": "Which crops should I grow this season?",
  "Check wheat price": "wheat price",
  "गेहूं का भाव": "wheat price",
  "ಗೋಧಿ ಬೆಲೆ": "wheat price",
  "గోధుమ ధర": "wheat price",
  "கோதுமை விலை": "wheat price",
  "गव्हाचा भाव": "wheat price",
  "Disease in my tomato": "disease in my tomato",
  "टमाटर में रोग": "disease in my tomato",
  "ಟೊಮ್ಯಾಟೊ ರೋಗ": "disease in my tomato",
  "టమాటో వ్యాధి": "disease in my tomato",
  "தக்காளி நோய்": "disease in my tomato",
  "टोमॅटोचा रोग": "disease in my tomato",
  "Weather this week": "weather this week",
  "इस हफ्ते मौसम": "weather this week",
  "ಈ ವಾರ ಹವಾಮಾನ": "weather this week",
  "ఈ వారం వాతావరణం": "weather this week",
  "இந்த வார வானிலை": "weather this week",
  "या आठवड्याचे हवामान": "weather this week",
  "Am I eligible for PM-KISAN?": "Am I eligible for PM-KISAN?",
  // Price chips
  "Check another crop": "crop price",
  "दूसरी फसल चेक करें": "crop price",
  "ಇನ್ನೊಂದು ಬೆಳೆ ತಪಾಸಣೆ": "crop price",
  "మరో పంట తనిఖీ": "crop price",
  "வேறு பயிர் சரிபார்க்க": "crop price",
  "दुसरे पीक तपासा": "crop price",
  "When to sell?": "When should I sell my crop?",
  "कब बेचें?": "When should I sell my crop?",
  "ಯಾವಾಗ ಮಾರಾಟ ಮಾಡಬೇಕು?": "When should I sell my crop?",
  "ఎప్పుడు అమ్మాలి?": "When should I sell my crop?",
  "எப்போது விற்கலாம்?": "When should I sell my crop?",
  "केव्हा विकायचे?": "When should I sell my crop?",
  // Disease chips
  "What treatment?": "What treatment for this disease?",
  "क्या उपचार?": "What treatment for this disease?",
  "ಏನು ಚಿಕಿತ್ಸೆ?": "What treatment for this disease?",
  "ఏం చికిత్స?": "What treatment for this disease?",
  "என்ன சிகிச்சை?": "What treatment for this disease?",
  "काय उपचार?": "What treatment for this disease?",
  "How to prevent?": "How to prevent this disease?",
  "कैसे रोकें?": "How to prevent this disease?",
  "ಹೇಗೆ ತಡೆಯಬೇಕು?": "How to prevent this disease?",
  "ఎలా నివారించాలి?": "How to prevent this disease?",
  "எப்படி தடுக்கலாம்?": "How to prevent this disease?",
  "कसे रोखायचे?": "How to prevent this disease?",
  "Contact KVK": "KVK contact details",
  "KVK से संपर्क": "KVK contact details",
  "KVK ಸಂಪರ್ಕ": "KVK contact details",
  "KVK సంప్రదించండి": "KVK contact details",
  "KVK தொடர்பு": "KVK contact details",
  "KVK शी संपर्क": "KVK contact details",
  // Weather chips
  "Should I irrigate today?": "Should I irrigate today?",
  "आज सिंचाई करूं?": "Should I irrigate today?",
  "ಇಂದು ನೀರಾವರಿ ಮಾಡಬೇಕೇ?": "Should I irrigate today?",
  "ఈరోజు నీళ్ళు పెట్టాలా?": "Should I irrigate today?",
  "இன்று நீர்ப்பாசனம் செய்யலாமா?": "Should I irrigate today?",
  "आज सिंचन करावे का?": "Should I irrigate today?",
  "Spray tomorrow?": "Can I spray tomorrow?",
  "कल स्प्रे करें?": "Can I spray tomorrow?",
  "ನಾಳೆ ಸ್ಪ್ರೇ?": "Can I spray tomorrow?",
  "రేపు స్ప్రే చేయాలా?": "Can I spray tomorrow?",
  "நாளை தெளிக்கலாமா?": "Can I spray tomorrow?",
  "उद्या फवारणी?": "Can I spray tomorrow?",
  "Harvest timing": "Best time to harvest",
  "कटाई का समय": "Best time to harvest",
  "ಕಟಾವು ಸಮಯ": "Best time to harvest",
  "కోత సమయం": "Best time to harvest",
  "அறுவடை நேரம்": "Best time to harvest",
  "कापणीची वेळ": "Best time to harvest",
  // Scheme chips
  "What documents needed?": "What documents are needed for this scheme?",
  "कौन से दस्तावेज़?": "What documents are needed for this scheme?",
  "ಯಾವ ದಾಖಲೆಗಳು?": "What documents are needed for this scheme?",
  "ఏ పత్రాలు?": "What documents are needed for this scheme?",
  "என்ன ஆவணங்கள்?": "What documents are needed for this scheme?",
  "कोणती कागदपत्रे?": "What documents are needed for this scheme?",
  "Other schemes": "What other schemes can I apply for?",
  "अन्य योजनाएं": "What other schemes can I apply for?",
  "ಇತರ ಯೋಜನೆಗಳು": "What other schemes can I apply for?",
  "ఇతర పథకాలు": "What other schemes can I apply for?",
  "மற்ற திட்டங்கள்": "What other schemes can I apply for?",
  "इतर योजना": "What other schemes can I apply for?",
};

/** The chat sends its last few turns so follow-up questions keep context. */
const MAX_HISTORY_TURNS = 8;

// ─── Helpers ──────────────────────────────────────────────────────────────────

function uid(): string {
  return Math.random().toString(36).slice(2, 11);
}

function formatTime(date: Date): string {
  return date.toLocaleTimeString("en-IN", {
    hour: "2-digit",
    minute: "2-digit",
    hour12: true,
  });
}

/** Answer text without the light markdown, for the clipboard and for speech. */
function plainText(text: string): string {
  return text
    .replace(/\*\*/g, "")
    .replace(/^\s*(?:[-•*]|\d+[.)])\s+/gm, "")
    .trim();
}

function conversationHistory(messages: Message[]): ChatHistoryTurn[] {
  return messages
    .filter((msg) => msg.id !== "welcome" && !msg.isError && msg.text.trim())
    .slice(-MAX_HISTORY_TURNS)
    .map((msg) => ({
      role: msg.sender === "user" ? ("user" as const) : ("bot" as const),
      text: msg.text,
    }));
}

// ─── Welcome message ──────────────────────────────────────────────────────────

function buildWelcomeMessage(lang: string): Message {
  const welcomeText: Record<string, string> = {
    en: "Namaste! 🙏 I'm **FarmGenius AI**. Ask me about crops, disease, weather or mandi prices. Type, or tap the mic and speak.",
    hi: "नमस्ते! 🙏 मैं **FarmGenius AI** हूं। फसल, रोग, मौसम या मंडी भाव के बारे में पूछें। टाइप करें, या माइक दबाकर बोलें।",
    kn: "ನಮಸ್ತೆ! 🙏 ನಾನು **FarmGenius AI**. ಬೆಳೆ, ರೋಗ, ಹವಾಮಾನ ಅಥವಾ ಮಾರುಕಟ್ಟೆ ಬೆಲೆ ಬಗ್ಗೆ ಕೇಳಿ. ಟೈಪ್ ಮಾಡಿ ಅಥವಾ ಮೈಕ್ ಒತ್ತಿ ಮಾತನಾಡಿ.",
    te: "నమస్తే! 🙏 నేను **FarmGenius AI**. పంట, వ్యాధి, వాతావరణం లేదా మార్కెట్ ధర గురించి అడగండి. టైప్ చేయండి లేదా మైక్ నొక్కి మాట్లాడండి.",
    ta: "நமஸ்தே! 🙏 நான் **FarmGenius AI**. பயிர், நோய், வானிலை அல்லது சந்தை விலை பற்றி கேளுங்கள். தட்டச்சு செய்யுங்கள் அல்லது மைக்கைத் தட்டி பேசுங்கள்.",
    mr: "नमस्ते! 🙏 मी **FarmGenius AI**. पीक, रोग, हवामान किंवा बाजारभाव बद्दल विचारा. टाइप करा, किंवा माइक दाबून बोला.",
  };
  return {
    id: "welcome",
    sender: "bot",
    timestamp: new Date(),
    text: welcomeText[lang] ?? welcomeText["en"],
    quickReplies: WELCOME_QUICK_REPLIES[lang] ?? WELCOME_QUICK_REPLIES["en"],
  };
}

// ─── Sub-components ───────────────────────────────────────────────────────────

/** Animated 3-dot typing indicator */
function TypingIndicator() {
  return (
    <motion.div
      initial={false}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 4 }}
      transition={{ duration: 0.25 }}
      className="flex items-end gap-2 mb-4"
    >
      <div className="w-8 h-8 rounded-full bg-surface-variant border border-farm-divider flex items-center justify-center flex-shrink-0">
        <Robot size={16} weight="fill" className="text-primary" />
      </div>
      <div className="bubble-bot flex items-center gap-1.5 py-4 px-5">
        {[0, 1, 2].map((i) => (
          <motion.span
            key={i}
            animate={{ y: [0, -5, 0] }}
            transition={{
              duration: 0.7,
              repeat: Infinity,
              delay: i * 0.16,
            }}
            className="w-2 h-2 rounded-full bg-text-secondary inline-block"
          />
        ))}
      </div>
    </motion.div>
  );
}

/** Renders **bold** inside one line of answer text. */
function Inline({ text }: { text: string }) {
  return (
    <>
      {text.split(/(\*\*[^*]+\*\*)/g).map((segment, i) => {
        if (segment.startsWith("**") && segment.endsWith("**")) {
          return (
            <strong key={i} className="font-semibold text-text-primary">
              {segment.slice(2, -2)}
            </strong>
          );
        }
        return <span key={i}>{segment}</span>;
      })}
    </>
  );
}

const BULLET = /^\s*[-•*]\s+(.*)$/;
const NUMBERED = /^\s*\d+[.)]\s+(.*)$/;

/** Answer text with bold, bullet lines and numbered lines rendered readably. */
function BotText({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  let items: string[] = [];
  let listType: "ul" | "ol" = "ul";

  const flush = () => {
    if (items.length === 0) return;
    const filled = items;
    items = [];
    blocks.push(
      listType === "ol" ? (
        <ol key={`list-${blocks.length}`} className="list-decimal pl-5 space-y-1">
          {filled.map((item, i) => (
            <li key={i}>
              <Inline text={item} />
            </li>
          ))}
        </ol>
      ) : (
        <ul key={`list-${blocks.length}`} className="list-disc pl-5 space-y-1">
          {filled.map((item, i) => (
            <li key={i}>
              <Inline text={item} />
            </li>
          ))}
        </ul>
      ),
    );
  };

  for (const rawLine of text.split("\n")) {
    const line = rawLine.replace(/\s+$/, "");
    const bullet = line.match(BULLET);
    const numbered = line.match(NUMBERED);

    if (bullet || numbered) {
      const nextType = numbered ? "ol" : "ul";
      if (items.length > 0 && nextType !== listType) flush();
      listType = nextType;
      items.push((bullet?.[1] ?? numbered?.[1] ?? "").trim());
      continue;
    }

    if (!line.trim()) continue;
    flush();
    blocks.push(
      <p key={`p-${blocks.length}`}>
        <Inline text={line} />
      </p>,
    );
  }
  flush();

  return <div className="space-y-2">{blocks}</div>;
}

interface MessageBubbleProps {
  message: Message;
  isLast: boolean;
  copied: boolean;
  speaking: boolean;
  canSpeak: boolean;
  onQuickReply: (text: string) => void;
  onCopy: (message: Message) => void;
  onListen: (message: Message) => void;
  onTellMore: () => void;
  onRegenerate: () => void;
}

function MessageBubble({
  message,
  isLast,
  copied,
  speaking,
  canSpeak,
  onQuickReply,
  onCopy,
  onListen,
  onTellMore,
  onRegenerate,
}: MessageBubbleProps) {
  const isBot = message.sender === "bot";
  const { t } = useTranslation();
  const showActions = isBot && message.id !== "welcome";
  const actionClass =
    "inline-flex items-center gap-1.5 min-h-[38px] px-2.5 rounded-sm border border-farm-divider bg-surface text-xs font-poppins font-semibold text-text-secondary hover:text-primary hover:border-primary/40 transition-colors";

  return (
    <motion.div
      layout
      initial={false}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ duration: 0.3 }}
      className={`flex items-end gap-2 mb-4 ${isBot ? "justify-start" : "justify-end"}`}
    >
      {/* Bot avatar */}
      {isBot && (
        <div className="w-8 h-8 rounded-full bg-surface-variant border border-farm-divider flex items-center justify-center flex-shrink-0 mb-0.5">
          <Robot size={16} weight="fill" className="text-primary" />
        </div>
      )}

      <div
        className={`flex flex-col gap-1 ${isBot ? "items-start" : "items-end"} max-w-[86%] sm:max-w-[75%]`}
      >
        {/* Uploaded image preview */}
        {message.imageUrl && (
          <img
            src={message.imageUrl}
            alt="Uploaded crop"
            className="rounded-md rounded-bl-none max-w-[200px] object-cover border border-farm-divider"
          />
        )}

        {/* Bubble */}
        <div className={isBot ? "bubble-bot" : "bubble-user"}>
          {isBot ? (
            <div className="font-noto text-sm leading-relaxed text-text-primary">
              <BotText text={message.text} />
            </div>
          ) : (
            <p className="font-noto text-sm leading-relaxed text-white">
              {message.text}
            </p>
          )}
        </div>

        {/* Time and the repeatable actions a farmer may need */}
        <div className="flex flex-wrap items-center gap-1.5 mt-0.5">
          <span className="text-[10px] font-noto text-text-secondary mr-1">
            {formatTime(message.timestamp)}
          </span>

          {showActions && (
            <>
              <button
                type="button"
                onClick={() => onCopy(message)}
                className={actionClass}
                aria-label={t("chat.copy")}
              >
                {copied ? <Check size={14} weight="bold" /> : <Copy size={14} />}
                <span>{copied ? t("chat.copied") : t("chat.copy")}</span>
              </button>

              {canSpeak && (
                <button
                  type="button"
                  onClick={() => onListen(message)}
                  className={actionClass}
                  aria-label={speaking ? t("chat.stop") : t("chat.listen")}
                >
                  {speaking ? (
                    <SpeakerSlash size={14} weight="fill" />
                  ) : (
                    <SpeakerHigh size={14} weight="fill" />
                  )}
                  <span>{speaking ? t("chat.stop") : t("chat.listen")}</span>
                </button>
              )}

              {isLast && (
                <>
                  <button
                    type="button"
                    onClick={onTellMore}
                    className="inline-flex items-center gap-1.5 min-h-[38px] px-2.5 rounded-sm border border-primary/40 bg-primary/5 text-xs font-poppins font-semibold text-primary hover:bg-primary/10 transition-colors"
                  >
                    <Plus size={14} weight="bold" />
                    <span>{t("chat.tell_more")}</span>
                  </button>
                  <button
                    type="button"
                    onClick={onRegenerate}
                    className={actionClass}
                    aria-label={t("chat.regenerate")}
                  >
                    <ArrowsClockwise size={14} />
                    <span>{t("chat.regenerate")}</span>
                  </button>
                </>
              )}
            </>
          )}
        </div>

        {/* Quick reply chips */}
        {isBot && message.quickReplies && message.quickReplies.length > 0 && (
          <div className="flex flex-wrap gap-2 mt-1">
            {message.quickReplies.map((qr) => (
              <motion.button
                key={qr}
                whileTap={{ scale: 0.98 }}
                onClick={() => onQuickReply(qr)}
                className="text-sm font-poppins font-semibold text-primary bg-surface
 border border-primary/25 rounded-sm px-3.5 py-2 min-h-[44px] inline-flex items-center text-left
 hover:bg-primary hover:text-white transition-colors duration-150"
              >
                {qr}
              </motion.button>
            ))}
          </div>
        )}
      </div>
    </motion.div>
  );
}

// ─── Speech helper ────────────────────────────────────────────────────────────

const LANG_TO_BCP47: Record<string, string> = {
  en: "en-IN",
  hi: "hi-IN",
  kn: "kn-IN",
  te: "te-IN",
  ta: "ta-IN",
  mr: "mr-IN",
};

/**
 * Warm, Indian voices to prefer when the computer has them. Windows ships
 * "Heera" and "Ravi" (English India). The natural voices (Neerja, Kalpana,
 * Swara) sound best; the name check below picks them first.
 */
const PREFERRED_VOICE_NAMES = [
  "neerja",
  "kalpana",
  "swara",
  "heera",
  "aarti",
  "kavya",
  "ravi",
  "prabhat",
];

/** Flat, old American voices that make the assistant sound robotic. */
const AVOIDED_VOICE_NAMES = ["david", "mark", "zira"];

/** Score a voice for the wanted language. -1 means it does not fit. */
function voiceScore(voice: SpeechSynthesisVoice, target: string): number {
  const lang = (voice.lang || "").toLowerCase();
  const name = (voice.name || "").toLowerCase();
  const targetLang = target.toLowerCase();
  const base = targetLang.split("-")[0];

  let score: number;
  if (lang === targetLang) score = 40;
  else if (lang.split("-")[0] === base) score = 30;
  else if (lang.startsWith("en-in")) score = 15;
  else return -1;

  if (name.includes("natural") || name.includes("neural")) score += 20;
  if (PREFERRED_VOICE_NAMES.some((hint) => name.includes(hint))) score += 8;
  if (AVOIDED_VOICE_NAMES.some((hint) => name.includes(hint))) score -= 6;
  return score;
}

/** The best local voice for the language, or null when there is none. */
function pickVoice(target: string): SpeechSynthesisVoice | null {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) {
    return null;
  }
  let best: SpeechSynthesisVoice | null = null;
  let bestScore = 0;
  for (const voice of window.speechSynthesis.getVoices()) {
    const score = voiceScore(voice, target);
    if (score > bestScore) {
      best = voice;
      bestScore = score;
    }
  }
  return best;
}

/**
 * Split the answer into sentence groups. Chrome stops long speech after about
 * 15 seconds; short groups also give a small pause at each full stop, which
 * sounds more like a person talking.
 */
function speechChunks(text: string, limit = 200): string[] {
  const clean = text.replace(/\s+/g, " ").trim();
  if (!clean) return [];
  const sentences = clean.match(/[^.!?\u0964]+[.!?\u0964]*/g) ?? [clean];
  const chunks: string[] = [];
  let current = "";

  for (const raw of sentences) {
    const sentence = raw.trim();
    if (!sentence) continue;
    if (sentence.length > limit) {
      if (current) {
        chunks.push(current);
        current = "";
      }
      for (const part of sentence.match(new RegExp(`[\\s\\S]{1,${limit}}`, "g")) ?? []) {
        chunks.push(part.trim());
      }
      continue;
    }
    if (!current) current = sentence;
    else if (`${current} ${sentence}`.length > limit) {
      chunks.push(current);
      current = sentence;
    } else current = `${current} ${sentence}`;
  }
  if (current) chunks.push(current);
  return chunks.filter(Boolean);
}

/**
 * The server voice reads a longer text in one go. Fewer joins between
 * requests keep the rhythm and the pauses natural, like a person talking.
 */
const SERVER_SPEECH_CHUNK_LIMIT = 600;

// ─── Main Component ───────────────────────────────────────────────────────────

export default function ChatPage() {
  const navigate = useNavigate();
  const { t } = useTranslation();
  const location = useLocation();
  const isOffline = useAppStore((s) => s.isOffline);
  const storedLang = useAppStore((s) => s.language);
  const user = useAppStore((s) => s.user);
  const setLanguage = useAppStore((s) => s.setLanguage);

  const [messages, setMessages] = useState<Message[]>(() => [
    buildWelcomeMessage(storedLang ?? "en"),
  ]);
  const [inputText, setInputText] = useState("");
  const [isTyping, setIsTyping] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [showLangPicker, setShowLangPicker] = useState(false);
  const [selectedLang, setSelectedLang] = useState<string>(storedLang ?? "en");
  const [isLoading, setIsLoading] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const [showJump, setShowJump] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [savedChats, setSavedChats] = useState<SavedChat[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const messagesListRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const recognitionRef = useRef<any>(null);
  const speechSessionRef = useRef(0);
  /** The audio element that is playing now (server voice). */
  const audioRef = useRef<HTMLAudioElement | null>(null);
  /** Resolves the current playback promise as "stopped" when Stop is pressed. */
  const audioStopRef = useRef<(() => void) | null>(null);
  /** MP3 blobs already fetched, keyed by language and sentence text. */
  const speechCacheRef = useRef<Map<string, Blob>>(new Map());
  const abortRef = useRef<AbortController | null>(null);
  const stopRequestedRef = useRef(false);
  const nearBottomRef = useRef(true);

  const canSpeak =
    typeof window !== "undefined" && "speechSynthesis" in window;

  // Pre-fill from navigation state (e.g. from ScanPage "Ask AI about this")
  useEffect(() => {
    const state = location.state as { prefill?: string } | null;
    if (state?.prefill) {
      setInputText(state.prefill);
      inputRef.current?.focus();
    }
  }, [location.state]);

  // Restore the signed-in farmer's previous conversation so a reload does not
  // silently wipe it; history is optional and failures leave a fresh chat.
  useEffect(() => {
    const userId = user?.user_id;
    if (!userId) return;
    let cancelled = false;

    historyService
      .list(20, 0)
      .then(({ entries }) => {
        if (cancelled || entries.length === 0) return;
        const restored: Message[] = [buildWelcomeMessage(selectedLang ?? "en")];
        [...entries].reverse().forEach((entry) => {
          const parsed = new Date(entry.timestamp);
          const timestamp = Number.isNaN(parsed.getTime())
            ? new Date()
            : parsed;
          restored.push({
            id: `history-${entry.id}-q`,
            sender: "user",
            timestamp,
            text: entry.query,
          });
          restored.push({
            id: `history-${entry.id}-a`,
            sender: "bot",
            timestamp,
            text: entry.response,
          });
        });
        setMessages(restored);
      })
      .catch(() => {
        // A fresh conversation still works when history cannot be loaded.
      });

    return () => {
      cancelled = true;
    };
  }, [user?.user_id]);

  // Previous chats for the drawer, newest first.
  useEffect(() => {
    if (!historyOpen) return;
    let cancelled = false;
    setHistoryLoading(true);
    historyService
      .list(20, 0)
      .then(({ entries }) => {
        if (!cancelled) setSavedChats(entries);
      })
      .catch(() => {
        if (!cancelled) setSavedChats([]);
      })
      .finally(() => {
        if (!cancelled) setHistoryLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [historyOpen]);

  // Stop speech when the page goes away.
  useEffect(() => {
    return () => {
      speechSessionRef.current += 1;
      const audio = audioRef.current;
      if (audio) {
        audio.pause();
        audio.src = "";
      }
      audioRef.current = null;
      audioStopRef.current?.();
      audioStopRef.current = null;
      if (canSpeak) window.speechSynthesis.cancel();
    };
  }, [canSpeak]);

  // Scroll to bottom whenever messages or typing state changes, but only when
  // the reader is already near the newest message. A farmer reading an older
  // answer is never pulled away from it.
  const scrollToBottom = useCallback(() => {
    const list = messagesListRef.current;
    if (list) {
      list.scrollTop = list.scrollHeight;
    } else {
      messagesEndRef.current?.scrollIntoView({ block: "end" });
    }
  }, []);

  useEffect(() => {
    if (!nearBottomRef.current) return;
    scrollToBottom();
    const timer = window.setTimeout(scrollToBottom, 160);
    return () => window.clearTimeout(timer);
  }, [messages, isTyping, scrollToBottom]);

  const handleScroll = useCallback(() => {
    const list = messagesListRef.current;
    if (!list) return;
    const near =
      list.scrollHeight - list.scrollTop - list.clientHeight < 120;
    nearBottomRef.current = near;
    setShowJump(!near);
  }, []);

  // Cache the curated answer pack so offline replies are the same text the
  // server serves online; a failed fetch keeps the previous pack.
  useEffect(() => {
    let cancelled = false;
    chatService
      .offlinePack()
      .then((pack) => {
        if (!cancelled) cachePack(pack);
      })
      .catch(() => {
        // Offline answers stay available from the last successful fetch.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Cleanup speech recognition on unmount
  useEffect(() => {
    return () => {
      if (recognitionRef.current) {
        recognitionRef.current.abort();
      }
      abortRef.current?.abort();
    };
  }, []);

  // ── Answer request ────────────────────────────────────────────────────────
  const requestAnswer = useCallback(
    async (
      text: string,
      imageUrl: string | undefined,
      turns: ChatHistoryTurn[],
    ) => {
      setIsLoading(true);
      setIsTyping(true);
      stopRequestedRef.current = false;
      const controller = new AbortController();
      abortRef.current = controller;

      let botText = "";
      let isError = false;

      if (imageUrl) {
        // A leaf photo goes to the disease model, not to the text chatbot.
        try {
          const response = await fetch(imageUrl);
          const blob = await response.blob();
          const data = await diseaseService.detect(
            new File([blob], "leaf.jpg", { type: blob.type || "image/jpeg" }),
          );

          const conf = Math.round(data.confidence * 100);
          botText = data.detected
            ? `🔬 **${data.disease_name}** detected with **${conf}% confidence**.\n\n`
            : `${data.is_healthy ? "✅ The plant looks healthy in this photo." : "🤔 Not confident enough to name a disease from this photo."}\n\n`;
          const shown: string[] = [];
          if (data.treatment.organic) {
            botText += `🌿 Organic: ${data.treatment.organic}\n`;
            shown.push(data.treatment.organic);
          }
          if (data.treatment.chemical) {
            botText += `💊 Chemical: ${data.treatment.chemical}\n`;
            shown.push(data.treatment.chemical);
          }
          if (data.treatment.dosage)
            botText += `📏 Dosage: ${data.treatment.dosage}\n`;
          for (const line of data.guidance ?? []) {
            if (!shown.includes(line)) botText += `• ${line}\n`;
          }
          botText += `\n${data.model.disclaimer}`;
        } catch {
          botText = t("scan.failed_desc");
          isError = true;
        }

        // The scan summary is composed in English; translate it when the UI is
        // in another language, keeping the English text if translation fails.
        if (selectedLang !== "en" && !isError) {
          try {
            const translated = await languageService.translate({
              text: botText,
              target_lang: selectedLang,
            });
            if (translated.translated_text)
              botText = translated.translated_text;
          } catch {
            // Keep the original summary rather than losing the scan result.
          }
        }
      } else if (!isOffline) {
        try {
          const data = await chatService.send(
            {
              query: text,
              language: selectedLang,
              history: turns,
            },
            controller.signal,
          );
          botText = data.response;
        } catch (err) {
          if (stopRequestedRef.current) {
            botText = t("chat.stopped");
            isError = true;
          } else if (err instanceof ApiError && err.status === 429) {
            // The server throttles bursts; tell the farmer to wait, not that
            // the assistant is broken.
            botText = t("chat.too_fast");
            isError = true;
          } else {
            botText = t("chat.error");
            isError = true;
          }
        }
      } else {
        // Offline: answer from the cached curated pack. If nothing matches,
        // say so instead of guessing.
        const pack = readCachedPack();
        const saved = pack ? findOfflineAnswer(text, pack) : null;
        botText =
          saved ?? t("chat.offline_no_answer");
      }

      abortRef.current = null;
      setIsTyping(false);
      setIsLoading(false);

      // Derive contextual quick replies in the right language
      const lang = selectedLang as keyof typeof QUICK_REPLIES_BY_CONTEXT.price;
      const lower = text.toLowerCase();
      const qr =
        lower.includes("price") ||
        lower.includes("mandi") ||
        lower.includes("bhav") ||
        lower.includes("ಬೆಲೆ") ||
        lower.includes("ధర")
          ? (QUICK_REPLIES_BY_CONTEXT.price[lang] ??
            QUICK_REPLIES_BY_CONTEXT.price["en"])
          : lower.includes("disease") ||
              lower.includes("pest") ||
              lower.includes("roga") ||
              lower.includes("ರೋಗ") ||
              lower.includes("వ్యాధి")
            ? (QUICK_REPLIES_BY_CONTEXT.disease[lang] ??
              QUICK_REPLIES_BY_CONTEXT.disease["en"])
            : lower.includes("weather") ||
                lower.includes("rain") ||
                lower.includes("mausam") ||
                lower.includes("ಮಳೆ")
              ? (QUICK_REPLIES_BY_CONTEXT.weather[lang] ??
                QUICK_REPLIES_BY_CONTEXT.weather["en"])
              : lower.includes("eligibility") ||
                  lower.includes("myscheme.gov") ||
                  lower.includes("scheme")
                ? (QUICK_REPLIES_BY_CONTEXT.scheme[lang] ??
                  QUICK_REPLIES_BY_CONTEXT.scheme["en"])
                : imageUrl
                  ? (QUICK_REPLIES_BY_CONTEXT.disease[lang] ??
                    QUICK_REPLIES_BY_CONTEXT.disease["en"])
                  : undefined;

      setMessages((prev) => [
        ...prev,
        {
          id: uid(),
          sender: "bot",
          timestamp: new Date(),
          text: botText,
          quickReplies: qr,
          isError,
        },
      ]);
    },
    [isOffline, selectedLang, t],
  );

  // ── Core send logic ───────────────────────────────────────────────────────
  const sendMessage = useCallback(
    (raw: string, imageUrl?: string, shownText?: string) => {
      const text = raw.trim();
      if (!text && !imageUrl) return;

      const turns = conversationHistory(messages);
      const userMsg: Message = {
        id: uid(),
        sender: "user",
        timestamp: new Date(),
        // A quick reply shows its short label; the server gets the full question.
        text: shownText?.trim() || text || t("chat.photo_uploaded"),
        imageUrl,
      };

      setMessages((prev) => [...prev, userMsg]);
      setInputText("");
      nearBottomRef.current = true;
      setShowJump(false);
      window.setTimeout(scrollToBottom, 0);
      void requestAnswer(text, imageUrl, turns);
    },
    [messages, requestAnswer, scrollToBottom, t],
  );

  const handleSend = useCallback(() => {
    if (inputText.trim() && !isLoading) {
      sendMessage(inputText);
    }
  }, [inputText, isLoading, sendMessage]);

  const handleKeyDown = useCallback(
    (e: KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSend();
      }
    },
    [handleSend],
  );

  const handleQuickReply = useCallback(
    (label: string) => {
      if (isLoading) return;
      // Send the full question, but keep the short label in the bubble.
      sendMessage(QUICK_REPLY_QUERIES[label] ?? label, undefined, label);
    },
    [isLoading, sendMessage],
  );

  const stopGeneration = useCallback(() => {
    stopRequestedRef.current = true;
    abortRef.current?.abort();
    abortRef.current = null;
    setIsTyping(false);
    setIsLoading(false);
  }, []);

  const handleCopy = useCallback(async (message: Message) => {
    try {
      await navigator.clipboard.writeText(plainText(message.text));
      setCopiedId(message.id);
      window.setTimeout(
        () => setCopiedId((current) => (current === message.id ? null : current)),
        1600,
      );
    } catch {
      // Clipboard can be blocked; the text stays readable on screen.
    }
  }, []);

  /** Stop whatever is speaking now: server audio and the device voice. */
  const stopSpeaking = useCallback(() => {
    speechSessionRef.current += 1;
    const audio = audioRef.current;
    if (audio) {
      audio.pause();
      audio.src = "";
      audioRef.current = null;
    }
    const release = audioStopRef.current;
    audioStopRef.current = null;
    release?.();
    if (canSpeak) window.speechSynthesis.cancel();
    setSpeakingId(null);
  }, [canSpeak]);

  /** Play one MP3; resolves true when it ends, false when stopped or failed. */
  const playBlob = useCallback(
    (blob: Blob) =>
      new Promise<boolean>((resolve) => {
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        audioRef.current = audio;
        let settled = false;
        const finish = (ok: boolean) => {
          if (settled) return;
          settled = true;
          URL.revokeObjectURL(url);
          if (audioRef.current === audio) audioRef.current = null;
          if (audioStopRef.current === stop) audioStopRef.current = null;
          resolve(ok);
        };
        const stop = () => finish(false);
        audioStopRef.current = stop;
        audio.onended = () => finish(true);
        audio.onerror = () => finish(false);
        audio.play().catch(() => finish(false));
      }),
    [],
  );

  /**
   * Device voice fallback. Used when the server voice fails or the phone is
   * offline, so the farmer still hears the answer.
   */
  const speakWithDevice = useCallback(
    (text: string, session: number) => {
      const chunks = speechChunks(plainText(text));
      if (!canSpeak || chunks.length === 0) {
        setSpeakingId(null);
        return;
      }
      const synth = window.speechSynthesis;
      const target = LANG_TO_BCP47[selectedLang] ?? "en-IN";
      const voice = pickVoice(target);
      chunks.forEach((chunk, index) => {
        const utterance = new SpeechSynthesisUtterance(chunk);
        // A local Indian voice sounds much warmer than the system default.
        if (voice) {
          utterance.voice = voice;
          utterance.lang = voice.lang;
        } else {
          utterance.lang = target;
        }
        utterance.rate = 1;
        utterance.pitch = 1;
        utterance.volume = 1;
        utterance.onend = () => {
          if (speechSessionRef.current !== session) return;
          if (index === chunks.length - 1) setSpeakingId(null);
        };
        utterance.onerror = () => {
          if (speechSessionRef.current === session) setSpeakingId(null);
        };
        synth.speak(utterance);
      });
    },
    [canSpeak, selectedLang],
  );

  /**
   * Speak an answer. The natural voice comes from the server, so it sounds the
   * same on every device and works in all six languages. The next sentence
   * group is fetched while the current one plays.
   */
  const handleListen = useCallback(
    (message: Message) => {
      if (speakingId === message.id) {
        stopSpeaking();
        return;
      }

      const text = plainText(message.text);
      const chunks = speechChunks(text, SERVER_SPEECH_CHUNK_LIMIT);
      if (chunks.length === 0) return;

      stopSpeaking();
      const session = speechSessionRef.current;
      setSpeakingId(message.id);

      const fetchChunk = (chunk: string): Promise<Blob | null> => {
        const key = `${selectedLang}:${chunk}`;
        const cached = speechCacheRef.current.get(key);
        if (cached) return Promise.resolve(cached);
        return chatService
          .speech({ text: chunk, language: selectedLang })
          .then((blob) => {
            speechCacheRef.current.set(key, blob);
            return blob;
          });
      };

      void (async () => {
        try {
          let pending: Promise<Blob | null> | null = fetchChunk(chunks[0]);
          for (let index = 0; index < chunks.length; index += 1) {
            const blob = await pending;
            if (speechSessionRef.current !== session) return;
            if (!blob || blob.size === 0) throw new Error("no audio");
            pending =
              index + 1 < chunks.length
                ? fetchChunk(chunks[index + 1]).catch(() => null)
                : null;
            const finished = await playBlob(blob);
            if (speechSessionRef.current !== session) return;
            if (!finished) throw new Error("stopped");
          }
          setSpeakingId(null);
        } catch {
          if (speechSessionRef.current !== session) return;
          // Server voice unavailable: fall back to the device voice.
          speakWithDevice(text, session);
        }
      })();
    },
    [playBlob, selectedLang, speakWithDevice, speakingId, stopSpeaking],
  );

  const lastBotIndex = (() => {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].sender === "bot") return i;
    }
    return -1;
  })();

  const canRegenerate = lastBotIndex > 0;

  const handleRegenerate = useCallback(() => {
    if (isLoading || lastBotIndex <= 0) return;
    const question = [...messages.slice(0, lastBotIndex)]
      .reverse()
      .find((msg) => msg.sender === "user");
    if (!question) return;
    const turns = conversationHistory(messages.slice(0, lastBotIndex));
    setMessages((prev) => prev.filter((_, i) => i !== lastBotIndex));
    nearBottomRef.current = true;
    void requestAnswer(question.text, question.imageUrl, turns);
  }, [isLoading, lastBotIndex, messages, requestAnswer]);

  const handleTellMore = useCallback(() => {
    if (isLoading) return;
    sendMessage(t("chat.tell_more_prompt"));
  }, [isLoading, sendMessage, t]);

  // ── Image upload ──────────────────────────────────────────────────────────
  const handleImageUpload = useCallback(
    (e: ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const url = URL.createObjectURL(file);
      sendMessage("", url);
      if (fileInputRef.current) fileInputRef.current.value = "";
    },
    [sendMessage],
  );

  // BUG 8 FIX: Real Web Speech API with BCP-47 language codes
  const toggleRecording = useCallback(() => {
    if (isRecording) {
      recognitionRef.current?.abort();
      recognitionRef.current = null;
      setIsRecording(false);
      return;
    }

    const SpeechRecognitionAPI =
      (window as any).SpeechRecognition ??
      (window as any).webkitSpeechRecognition;

    if (!SpeechRecognitionAPI) {
      // Fallback stub for browsers without Web Speech API (e.g. Firefox)
      setIsRecording(true);
      setTimeout(() => {
        setIsRecording(false);
        const stubs: Record<string, string> = {
          hi: "मेरी गेहूं की पत्ती पीली हो रही है, क्या करूं?",
          kn: "ನನ್ನ ಟೊಮ್ಯಾಟೊ ಎಲೆಗಳು ಹಳದಿ ಆಗುತ್ತಿವೆ, ಏನು ಮಾಡಲಿ?",
          te: "నా గోధుమ ఆకులు పసుపు రంగులోకి మారుతున్నాయి, ఏమి చేయాలి?",
          ta: "என் கோதுமை இலைகள் மஞ்சள் ஆகின்றன, என்ன செய்வது?",
          mr: "माझ्या गव्हाची पाने पिवळी पडत आहेत, काय करू?",
          en: "My wheat leaves are turning yellow, what should I do?",
        };
        setInputText(stubs[selectedLang] ?? stubs["en"]);
        inputRef.current?.focus();
      }, 3000);
      return;
    }

    const recognition: any = new SpeechRecognitionAPI();
    recognition.lang = LANG_TO_BCP47[selectedLang] ?? "en-IN";
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onresult = (event: any) => {
      const transcript = event.results[0]?.[0]?.transcript ?? "";
      if (transcript) {
        setInputText(transcript);
        inputRef.current?.focus();
      }
    };

    recognition.onerror = () => {
      setIsRecording(false);
      recognitionRef.current = null;
    };

    recognition.onend = () => {
      setIsRecording(false);
      recognitionRef.current = null;
    };

    recognitionRef.current = recognition;
    recognition.start();
    setIsRecording(true);
  }, [isRecording, selectedLang]);

  // BUG 14 FIX: Update welcome message and lang state when language changes
  const handleLangChange = useCallback(
    (langCode: string) => {
      setSelectedLang(langCode);
      setLanguage(langCode);
      setShowLangPicker(false);
      // If no messages beyond welcome, rebuild welcome in new language
      setMessages((prev) => {
        if (prev.length === 1 && prev[0].id === "welcome") {
          return [buildWelcomeMessage(langCode)];
        }
        return prev;
      });
    },
    [setLanguage],
  );

  const startNewChat = useCallback(() => {
    setMessages([buildWelcomeMessage(selectedLang)]);
    setInputText("");
    setHistoryOpen(false);
    nearBottomRef.current = true;
    inputRef.current?.focus();
  }, [selectedLang]);

  const openSavedChat = useCallback(
    (entry: SavedChat) => {
      const parsed = new Date(entry.timestamp);
      const timestamp = Number.isNaN(parsed.getTime()) ? new Date() : parsed;
      setMessages([
        buildWelcomeMessage(selectedLang),
        {
          id: `saved-${entry.id}-q`,
          sender: "user",
          timestamp,
          text: entry.query,
        },
        {
          id: `saved-${entry.id}-a`,
          sender: "bot",
          timestamp,
          text: entry.response,
        },
      ]);
      setHistoryOpen(false);
      nearBottomRef.current = true;
      window.setTimeout(scrollToBottom, 0);
    },
    [scrollToBottom, selectedLang],
  );

  const currentLang = LANGUAGES.find((l) => l.code === selectedLang);
  const isLastBot = (index: number) => index === messages.length - 1;

  return (
    <div
      className="relative flex flex-col bg-bg overflow-hidden"
      style={{ height: "calc(100vh - 4rem)" }}
    >
      {/* ── AppBar ─────────────────────────────────────────────────────── */}
      <motion.div
        initial={false}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.35 }}
        className="flex items-center gap-2 px-3 py-3 bg-ink border-b-2 border-ink text-surface
 flex-shrink-0 z-10"
      >
        {/* Back */}
        <motion.button
          whileHover={{ scale: 1.08 }}
          whileTap={{ scale: 0.92 }}
          onClick={() => navigate("/dashboard")}
          className="w-11 h-11 rounded-md hover:bg-white/10 transition-colors
 flex items-center justify-center"
          aria-label="Go back"
        >
          <ArrowLeft size={20} weight="fill" className="text-surface" />
        </motion.button>

        {/* Avatar + title */}
        <div className="flex items-center gap-2 flex-1 min-w-0">
          <div className="w-10 h-10 rounded-md bg-accent flex items-center justify-center flex-shrink-0">
            <Robot size={22} weight="fill" className="text-ink" />
          </div>
          <div className="min-w-0">
            <h1 className="font-poppins font-extrabold text-lg text-surface leading-tight truncate">
              FarmGenius AI
            </h1>
            <p className="text-xs font-noto text-surface/70 flex items-center gap-1">
              {isOffline ? (
                <>
                  <WifiX size={10} weight="fill" className="text-farm-error" />
                  <span>{t("chat.offline")}</span>
                </>
              ) : (
                <>
                  <motion.span
                    animate={{ opacity: [1, 0.3, 1] }}
                    transition={{ duration: 2, repeat: Infinity }}
                    className="w-1.5 h-1.5 rounded-full bg-farm-success inline-block"
                  />
                  <WifiHigh
                    size={10}
                    weight="fill"
                    className="text-farm-success"
                  />
                  <span>{t("chat.online")}</span>
                </>
              )}
            </p>
          </div>
        </div>

        {/* Previous chats */}
        <motion.button
          whileHover={{ scale: 1.05 }}
          whileTap={{ scale: 0.95 }}
          onClick={() => setHistoryOpen(true)}
          className="w-11 h-11 rounded-md flex items-center justify-center bg-white/10 border border-white/25
 hover:bg-surface hover:text-ink transition-colors text-surface"
          aria-label={t("chat.history")}
          title={t("chat.history")}
        >
          <ClockCounterClockwise size={18} weight="bold" />
        </motion.button>

        {/* Language selector */}
        <div className="relative">
          <motion.button
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            onClick={() => setShowLangPicker((v) => !v)}
            className="flex items-center gap-1.5 bg-white/10 rounded-md px-3 py-2 min-h-[44px] font-poppins font-semibold text-sm text-surface border border-white/25
 hover:bg-surface hover:text-ink transition-colors"
            aria-label="Select language"
          >
            <Translate size={14} />
            <span>{currentLang?.nativeLabel ?? "EN"}</span>
          </motion.button>

          {showLangPicker && (
            <div
              className="absolute right-0 top-full mt-2 bg-surface rounded-md shadow-card-hover
 border border-farm-divider z-50 overflow-hidden min-w-[140px]"
            >
              {LANGUAGES.map((lang) => (
                <button
                  key={lang.code}
                  onClick={() => handleLangChange(lang.code)}
                  className={`w-full flex items-center justify-between px-4 py-2.5 text-sm font-noto
 hover:bg-surface-variant transition-colors ${
   selectedLang === lang.code
     ? "bg-surface-variant text-primary font-semibold"
     : "text-text-primary"
 }`}
                >
                  <span>{lang.nativeLabel}</span>
                  {selectedLang === lang.code && (
                    <span className="text-primary text-xs font-poppins font-bold">
                      ✓
                    </span>
                  )}
                </button>
              ))}
            </div>
          )}
        </div>
      </motion.div>

      {/* ── Messages List ──────────────────────────────────────────────── */}
      <div className="relative flex-1 min-h-0">
        <div
          ref={messagesListRef}
          onScroll={handleScroll}
          className="h-full overflow-y-auto px-4 py-4"
          role="log"
          aria-live="polite"
          aria-relevant="additions"
          aria-label="Chat messages"
          onClick={() => setShowLangPicker(false)}
        >
          <div className="max-w-2xl lg:max-w-3xl mx-auto">
            {/* Date chip */}
            <div className="flex items-center gap-3 mb-6">
              <div className="flex-1 h-px bg-farm-divider" />
              <span className="text-xs font-noto text-text-secondary px-2 flex-shrink-0">
                {t("chat.today")}
              </span>
              <div className="flex-1 h-px bg-farm-divider" />
            </div>

            {/* Message bubbles */}
            <AnimatePresence initial={false}>
              {messages.map((msg, index) => (
                <MessageBubble
                  key={msg.id}
                  message={msg}
                  isLast={isLastBot(index) && canRegenerate}
                  copied={copiedId === msg.id}
                  speaking={speakingId === msg.id}
                  canSpeak={canSpeak}
                  onQuickReply={handleQuickReply}
                  onCopy={handleCopy}
                  onListen={handleListen}
                  onTellMore={handleTellMore}
                  onRegenerate={handleRegenerate}
                />
              ))}
            </AnimatePresence>

            {/* Typing indicator */}
            <AnimatePresence>
              {isTyping && <TypingIndicator key="typing" />}
            </AnimatePresence>

            {/* Scroll anchor */}
            <div ref={messagesEndRef} className="h-2" />
          </div>
        </div>

        {/* Jump to newest, only when the reader scrolled up */}
        <AnimatePresence>
          {showJump && (
            <motion.button
              initial={false}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 8 }}
              onClick={() => {
                nearBottomRef.current = true;
                setShowJump(false);
                scrollToBottom();
              }}
              className="absolute bottom-3 left-1/2 -translate-x-1/2 z-20 inline-flex items-center gap-1.5
 min-h-[40px] px-3.5 rounded-full bg-ink text-surface font-poppins font-semibold text-xs
 shadow-card-hover hover:bg-ink-mute transition-colors"
            >
              <ArrowDown size={14} weight="bold" />
              {t("chat.jump_newest")}
            </motion.button>
          )}
        </AnimatePresence>
      </div>

      {/* ── Recording Indicator Banner ─────────────────────────────────── */}
      <AnimatePresence>
        {isRecording && (
          <motion.div
            initial={false}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 10 }}
            className="flex items-center justify-center gap-3 py-2 bg-farm-error/10 border-t border-farm-error/25 flex-shrink-0"
          >
            <motion.div
              animate={{ scale: [1, 1.3, 1], opacity: [1, 0.5, 1] }}
              transition={{ duration: 1.1, repeat: Infinity }}
              className="w-3 h-3 rounded-full bg-farm-error"
            />
            <span className="font-noto text-sm text-farm-error font-semibold">
              {t("chat.listening_banner")}
            </span>
            <button
              onClick={toggleRecording}
              className="text-farm-error text-xs font-poppins font-bold underline"
            >
              {t("chat.cancel")}
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* ── Input Bar ──────────────────────────────────────────────────── */}
      <motion.div
        initial={false}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.35, delay: 0.1 }}
        className="flex-shrink-0 bg-surface border-t border-farm-divider px-3 py-3
 shadow-[0_-4px_12px_rgba(0,0,0,0.05)]"
      >
        <div className="max-w-2xl lg:max-w-3xl mx-auto flex items-end gap-2">
          {/* Image attach */}
          <motion.button
            whileHover={{ scale: 1.06 }}
            whileTap={{ scale: 0.94 }}
            onClick={() => fileInputRef.current?.click()}
            disabled={isLoading}
            title={t("chat.photo")}
            className="w-[52px] h-[52px] rounded-full bg-surface-variant flex items-center justify-center
 text-text-secondary hover:bg-primary/10 hover:text-primary
 transition-all duration-200 flex-shrink-0 disabled:opacity-40"
            aria-label={t("chat.photo")}
          >
            <ImageIcon size={22} weight="duotone" />
          </motion.button>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            className="hidden"
            onChange={handleImageUpload}
          />

          {/* Text area */}
          <div className="flex-1">
            <textarea
              ref={inputRef}
              value={inputText}
              onChange={(e: ChangeEvent<HTMLTextAreaElement>) => {
                setInputText(e.target.value);
                e.target.style.height = "auto";
                e.target.style.height = `${Math.min(e.target.scrollHeight, 120)}px`;
              }}
              onKeyDown={handleKeyDown}
              disabled={isLoading || isRecording}
              placeholder={
                isRecording ? t("chat.listening") : t("chat.placeholder")
              }
              rows={1}
              className="input-field py-3 px-5 resize-none overflow-hidden leading-relaxed
 text-base rounded-md min-h-[52px] max-h-[120px] disabled:opacity-60"
              style={{ height: "52px" }}
            />
          </div>

          {/* Voice button */}
          <motion.button
            whileHover={{ scale: 1.06 }}
            whileTap={{ scale: 0.94 }}
            onClick={toggleRecording}
            disabled={isLoading}
            title={t("chat.voice")}
            className={`w-[52px] h-[52px] rounded-full flex items-center justify-center flex-shrink-0
 transition-colors duration-150 disabled:opacity-40
 ${
   isRecording
     ? "bg-farm-error text-white shadow-[0_0_0_4px_rgba(198,40,40,0.2)]"
     : "bg-surface-variant text-text-secondary hover:bg-primary/10 hover:text-primary"
 }`}
            aria-label={isRecording ? "Stop recording" : t("chat.voice")}
          >
            {isRecording ? (
              <MicrophoneSlash size={22} weight="fill" />
            ) : (
              <Microphone size={22} weight="duotone" />
            )}
          </motion.button>

          {/* Send, or Stop while an answer is on its way */}
          <motion.button
            whileHover={{ scale: 1.06 }}
            whileTap={{ scale: 0.94 }}
            onClick={isLoading ? stopGeneration : handleSend}
            disabled={!isLoading && !inputText.trim()}
            className={`w-[52px] h-[52px] rounded-md flex items-center justify-center
 flex-shrink-0 transition-colors duration-150 disabled:opacity-40 disabled:cursor-not-allowed
 ${isLoading ? "bg-ink text-surface hover:bg-ink-mute" : "bg-primary text-white hover:bg-primary-dark"}`}
            aria-label={isLoading ? t("chat.stop") : t("chat.send")}
            title={isLoading ? t("chat.stop") : t("chat.send")}
          >
            <AnimatePresence mode="wait">
              {isLoading ? (
                <motion.div
                  key="stop"
                  initial={false}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0, scale: 0.7 }}
                >
                  <Stop size={20} weight="fill" />
                </motion.div>
              ) : (
                <motion.div
                  key="send"
                  initial={false}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0, scale: 0.7 }}
                >
                  <PaperPlaneRight size={20} weight="fill" />
                </motion.div>
              )}
            </AnimatePresence>
          </motion.button>
        </div>

        {/* AI disclaimer */}
        <p className="text-center text-xs font-noto text-ink-mute mt-2 max-w-2xl lg:max-w-3xl mx-auto">
          AI responses are advisory only. For critical decisions, consult your
          local KVK agronomist.
        </p>
      </motion.div>

      {/* ── Previous chats drawer ──────────────────────────────────────── */}
      {historyOpen && (
        <div className="absolute inset-0 z-40 flex">
          <aside
            className="w-[86%] max-w-sm h-full bg-surface border-r border-farm-divider shadow-card-hover flex flex-col"
            role="dialog"
            aria-modal="true"
            aria-label={t("chat.history")}
          >
            <div className="flex items-center justify-between px-4 py-3 border-b border-farm-divider">
              <h2 className="font-poppins font-extrabold text-base text-text-primary">
                {t("chat.history")}
              </h2>
              <button
                onClick={() => setHistoryOpen(false)}
                className="w-11 h-11 rounded-md flex items-center justify-center text-text-secondary hover:bg-surface-variant hover:text-text-primary transition-colors"
                aria-label={t("chat.close")}
              >
                <X size={18} weight="bold" />
              </button>
            </div>

            <button
              onClick={startNewChat}
              className="mx-3 mt-3 min-h-[48px] rounded-md bg-primary text-white font-poppins font-semibold text-sm
 inline-flex items-center justify-center gap-2 hover:bg-primary-dark transition-colors"
            >
              <Plus size={18} weight="bold" />
              {t("chat.new_chat")}
            </button>

            <p className="px-4 pt-3 pb-1 text-xs font-noto text-text-secondary">
              {t("chat.history_hint")}
            </p>

            <div className="flex-1 overflow-y-auto px-3 py-2">
              {historyLoading ? (
                <div className="flex justify-center py-8">
                  <div className="w-6 h-6 rounded-full border-2 border-farm-divider border-t-primary animate-spin" />
                </div>
              ) : savedChats.length === 0 ? (
                <p className="px-2 py-8 text-sm font-noto text-text-secondary text-center">
                  {t("chat.history_empty")}
                </p>
              ) : (
                savedChats.map((entry) => {
                  const parsed = new Date(entry.timestamp);
                  const date = Number.isNaN(parsed.getTime())
                    ? ""
                    : parsed.toLocaleDateString(undefined, {
                        day: "numeric",
                        month: "short",
                      });
                  return (
                    <button
                      key={entry.id}
                      onClick={() => openSavedChat(entry)}
                      className="w-full text-left px-3 py-3 rounded-md border border-transparent
 hover:bg-surface-variant hover:border-farm-divider transition-colors"
                    >
                      <p className="font-poppins font-semibold text-sm text-text-primary truncate">
                        {entry.query}
                      </p>
                      <p className="font-noto text-xs text-text-secondary truncate mt-1">
                        {plainText(entry.response)}
                      </p>
                      {date && (
                        <p className="font-noto text-[10px] text-ink-mute mt-1">
                          {date}
                        </p>
                      )}
                    </button>
                  );
                })
              )}
            </div>
          </aside>

          <button
            className="flex-1 bg-ink/40"
            onClick={() => setHistoryOpen(false)}
            aria-label={t("chat.close")}
          />
        </div>
      )}
    </div>
  );
}
