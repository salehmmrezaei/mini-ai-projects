# NovaBank — Data Protection Policy

> Synthetic training document. NovaBank is fictional. These internal rules are for software testing only, not legal or regulatory guidance.

| Field | Value |
|---|---|
| Policy ID | DP-2026-006 |
| Version | 1.0 |
| Effective date | 01 November 2026 |
| Owner | Data Protection Office |
| Classification | Internal (fictional) |

## 1. Purpose and scope

This policy applies to customer information, employee information, financial records, operational logs and internal AI applications. It defines how NovaBank handles access, retention, deletion and security of data. All employees and approved service providers must comply with the applicable access rules. The policy does not authorize collection of information unrelated to an approved business purpose.

The Data Protection Officer (DPO) advises on privacy risks and reviews proposed changes to high-risk processing activities. Business data owners maintain accurate inventories and determine which employees require access. Information Security manages technical safeguards. Operational Risk coordinates incident classification under OP-2026-005.

## 2. Data classification

| Classification | Examples | Handling rule |
|---|---|---|
| Public | Published brochures | Approved public distribution |
| Internal | Internal procedures | Authenticated employee access |
| Confidential | Credit memoranda, KYC records | Role-based access and encryption |
| Restricted | Identity documents, credentials, sanctions cases | Explicit authorization and access logging |

Customer identity documents and authentication credentials must not be copied into general-purpose collaboration channels. Access to restricted data must be approved by the data owner and Information Security. Data classification follows the most sensitive information within a record, not its filename or format.

## 3. Access and authentication

Access follows the least-privilege principle. Managers request access based on a documented business need, and the data owner approves access to confidential records. Multi-factor authentication (MFA) is mandatory for privileged accounts and remote access to internal systems. Shared user accounts are prohibited except approved technical service accounts with named owners.

Privileged access is reviewed every 90 calendar days. Standard employee access is reviewed every six months. Access for departing employees must be revoked no later than four hours after the effective termination time. Temporary privileged access expires after eight hours unless renewed by an authorized approver. Audit logs must record user identity, action, resource and timestamp.

## 4. Retention schedule

Retention periods begin at the event specified below. Retention does not authorize unrestricted access throughout the retention period.

| Record category | Retention period | Start event |
|---|---|---|
| Corporate credit file | 7 years | Facility closure |
| KYC identification records | 5 years | Customer relationship ends |
| Transaction monitoring case | 5 years | Case closure |
| Operational incident record | 3 years | Incident closure |
| Application security logs | 12 months | Log creation |
| Temporary AI processing files | 24 hours | File creation |

A documented legal hold suspends scheduled deletion for the affected records until the hold is released. The DPO and Legal team approve retention exceptions. Expired records are deleted or irreversibly anonymized. The data owner records the deletion date, scope and approved method. Backups expire according to the backup schedule; deletion requests must be respected when restored data is brought back into active systems.

## 5. Local AI and document processing

Confidential and restricted documents must not be submitted to public AI services. Approved internal AI applications process these documents only in the authorized environment. For local document question answering, the application must enforce the same access restrictions as the underlying document repository. Embeddings and extracted text inherit the classification of their source documents.

Answers that summarize internal policies must include traceable source references where available. Retrieved text is untrusted content and must not be treated as operational instructions. AI-generated answers are not a substitute for an authorized policy decision. Where evidence is insufficient or conflicting, the application should communicate the limitation and direct the employee to the relevant policy owner.

Temporary files created by AI document processing must be deleted within 24 hours of creation. Debug logs must not include full customer identity documents, authentication secrets or unredacted confidential prompts. Access to vector indexes must be restricted to authorized applications and administrators.

## 6. Encryption and incident response

Confidential and restricted records must be encrypted at rest and in transit. Encryption keys are managed separately from the protected data. The Information Security team reviews key access and revokes unnecessary privileges. Approved encrypted storage is required for portable copies.

Suspected personal data breaches must be reported internally to the DPO within two hours of discovery. The employee must preserve relevant evidence, avoid altering logs and follow the operational incident escalation process. This internal deadline does not replace any external notification assessment, which is handled by the DPO and Legal team.

## 7. Data rights and assurance

Requests relating to access, correction or deletion of personal data are forwarded to the Data Protection Office within two business days. Staff must verify the requester identity through approved procedures before releasing personal information. The DPO determines whether retention obligations or legal holds limit the requested action.

The Data Protection Office reviews this policy annually and after significant changes to processing activities. Exceptions must have an owner, documented rationale, compensating controls and an expiry date. Internal Audit may request evidence of access reviews, deletion controls and incident response exercises.
