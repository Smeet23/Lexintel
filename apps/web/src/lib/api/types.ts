/**
 * Names for the API's response and request shapes. They come from the backend's OpenAPI schema
 * (schema.d.ts, regenerated with `pnpm gen:api`), so they always match what the API returns.
 */
import type { components } from "./schema"

type Schemas = components["schemas"]

// Matters
export type Matter = Schemas["MatterResponse"]
export type CreatedMatter = Schemas["CreatedMatterResponse"]
export type MatterStatus = Matter["status"]
export type CancelResult = Schemas["CancelResponse"]
export type Deleted = Schemas["Deleted"]

// Documents
export type MatterDocument = Schemas["DocumentResponse"]
export type IngestionWarning = Schemas["IngestionWarning"]
export type Chunk = Schemas["ChunkResponse"]
export type SourceSpan = Schemas["SourceSpan"]

export interface DocumentFilters {
  type?: string
  date_from?: string
  date_to?: string
  party?: string
}

// Metadata
export type DocumentSchema = Schemas["SchemaDescription"]
export type FieldDefinition = Schemas["FieldDefinition"]
export type ValueType = Schemas["ValueType"]
export type FieldStatus = Schemas["Status"]
export type MetadataValue = Schemas["MetadataValue"]
export type Classification = Schemas["Classification"]
export type Extraction = Schemas["Extraction"]
export type DocumentMetadata = Schemas["DocumentMetadataResponse"]
export type MetadataCorrection = Schemas["MetadataCorrection"]

// Questions and conversations
export type AskResponse = Schemas["AskResponse"]
export type AnswerStatus = AskResponse["answer_status"]
export type Source = Schemas["Source"]
export type GroundedCitation = Schemas["GroundedCitation"]
export type ConversationSummary = Schemas["ConversationSummary"]
export type CreatedConversation = Schemas["CreatedConversation"]
export type ConversationDetail = Schemas["ConversationDetail"]
export type QueryRecord = Schemas["QueryRecord"]
export type DeletedQueries = Schemas["DeletedQueries"]
