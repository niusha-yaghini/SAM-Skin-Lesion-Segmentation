# ADR 0001: Modular monolith
Status: Accepted in project plan

Use React + TypeScript and FastAPI, with separate data, inference, training and evaluation modules. Training runs independently of HTTP requests. Model adapters normalize predictions to original image coordinates and expose optional prompt capabilities. SQLite is proposed, not finalized. No microservices for the initial scope.

Consequence: maintain module boundaries without distributed infrastructure. Adapter interfaces will be implemented when inference requirements are validated.
