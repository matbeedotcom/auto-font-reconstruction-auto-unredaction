import { useCallback, useState } from "react";
import { uploadDocument } from "../api/client";
import type { DocumentUploadResponse } from "../api/types";

interface Props {
  onUploaded: (doc: DocumentUploadResponse) => void;
}

export function DocumentUpload({ onUploaded }: Props) {
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);

  const handleFile = useCallback(
    async (file: File) => {
      if (!file.name.toLowerCase().endsWith(".pdf")) {
        alert("Please upload a PDF file");
        return;
      }
      setUploading(true);
      try {
        const doc = await uploadDocument(file);
        onUploaded(doc);
      } catch (e) {
        alert(`Upload failed: ${e}`);
      } finally {
        setUploading(false);
      }
    },
    [onUploaded]
  );

  return (
    <div
      className={`upload-zone ${dragging ? "dragging" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const file = e.dataTransfer.files[0];
        if (file) handleFile(file);
      }}
      onClick={() => {
        const input = document.createElement("input");
        input.type = "file";
        input.accept = ".pdf";
        input.onchange = () => {
          const file = input.files?.[0];
          if (file) handleFile(file);
        };
        input.click();
      }}
    >
      {uploading ? (
        <span className="upload-spinner">Uploading...</span>
      ) : (
        <>
          <span className="upload-icon">+</span>
          <span>Drop PDF here or click to upload</span>
        </>
      )}
    </div>
  );
}
