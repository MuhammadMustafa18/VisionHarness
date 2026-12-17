import React, { useMemo } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { Renderer } from "@openuidev/react-lang";
import { ThemeProvider, openuiChatLibrary } from "@openuidev/react-ui";

interface OpenUIMessageRendererProps {
  text: string;
  theme?: "dark" | "light";
  isStreaming?: boolean;
  onUserAction?: (promptText: string) => void;
}

type Segment =
  | { kind: "markdown"; content: string }
  | { kind: "openui"; content: string };

function splitOpenUISegments(raw: string): Segment[] {
  const cleaned = (raw || "")
    .replace(/<think>[\s\S]*?<\/think>/gi, "")
    .replace(/^[\s\S]*?<\/think>\s*/i, "")
    .trim();
  if (!cleaned) return [];

  const segments: Segment[] = [];
  const regex = /```(?:openui|openui-lang)\s*\n([\s\S]*?)```/gi;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = regex.exec(cleaned)) !== null) {
    if (match.index > lastIndex) {
      const md = cleaned.slice(lastIndex, match.index).trim();
      if (md) segments.push({ kind: "markdown", content: md });
    }
    const uiCode = (match[1] || "").trim();
    if (uiCode) segments.push({ kind: "openui", content: uiCode });
    lastIndex = regex.lastIndex;
  }

  if (lastIndex < cleaned.length) {
    const tail = cleaned.slice(lastIndex).trim();
    if (tail) segments.push({ kind: "markdown", content: tail });
  }

  return segments;
}

export const OpenUIMessageRenderer: React.FC<OpenUIMessageRendererProps> = ({
  text,
  theme = "dark",
  isStreaming = false,
  onUserAction,
}) => {
  const segments = useMemo(() => splitOpenUISegments(text), [text]);

  if (segments.length === 0) return null;

  return (
    <div className="space-y-2.5">
      {segments.map((seg, idx) =>
        seg.kind === "openui" ? (
          <div key={idx} className="w-full overflow-x-auto rounded-xl">
            <ThemeProvider mode={theme}>
              <Renderer
                response={seg.content}
                library={openuiChatLibrary}
                isStreaming={isStreaming}
                onAction={(evt: any) => {
                  if (!onUserAction) return;
                  const label =
                    evt?.params?.prompt ||
                    evt?.params?.label ||
                    evt?.type ||
                    "";
                  if (typeof label === "string" && label.trim()) {
                    onUserAction(label.trim());
                  }
                }}
              />
            </ThemeProvider>
          </div>
        ) : (
          <ReactMarkdown key={idx} remarkPlugins={[remarkGfm]}>
            {seg.content}
          </ReactMarkdown>
        )
      )}
    </div>
  );
};
