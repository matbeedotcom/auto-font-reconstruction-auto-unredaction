import { useState, useEffect, useRef } from "react";
import { pageImageUrl, getPageInfo } from "../api/client";
import type { RedactionResult, PageInfo } from "../api/types";
import { RedactionOverlay } from "./RedactionOverlay";

interface Props {
  docId: string;
  pageNum: number;
  zoom: number;
  redactions: RedactionResult[];
  selectedRedaction: number | null;
  onSelectRedaction: (index: number) => void;
}

export function PageViewer({
  docId,
  pageNum,
  zoom,
  redactions,
  selectedRedaction,
  onSelectRedaction,
}: Props) {
  const [pageInfo, setPageInfo] = useState<PageInfo | null>(null);
  const [imgLoaded, setImgLoaded] = useState(false);
  const imgRef = useRef<HTMLImageElement>(null);

  useEffect(() => {
    setImgLoaded(false);
    getPageInfo(docId, pageNum).then(setPageInfo);
  }, [docId, pageNum]);

  const imgWidth = pageInfo ? pageInfo.width * zoom : 0;
  const imgHeight = pageInfo ? pageInfo.height * zoom : 0;

  return (
    <div className="page-viewer">
      <div
        className="page-container"
        style={{
          position: "relative",
          width: imgWidth || "auto",
          height: imgHeight || "auto",
        }}
      >
        <img
          ref={imgRef}
          src={pageImageUrl(docId, pageNum, zoom)}
          alt={`Page ${pageNum}`}
          className="page-image"
          onLoad={() => setImgLoaded(true)}
          style={{ display: imgLoaded ? "block" : "none" }}
        />
        {!imgLoaded && (
          <div className="page-loading">Loading page...</div>
        )}
        {imgLoaded && redactions.length > 0 && (
          <RedactionOverlay
            redactions={redactions}
            selectedIndex={selectedRedaction}
            onSelect={onSelectRedaction}
            zoom={zoom}
            imageWidth={imgWidth}
            imageHeight={imgHeight}
          />
        )}
      </div>
    </div>
  );
}
