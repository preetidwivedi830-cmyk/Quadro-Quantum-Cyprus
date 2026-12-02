. AI Workspace
- AI chat interface.
- Gemini 2.5 Flash integration.
- Intelligent routing for scientific questions.
- Separate scientific-engine routing instead of automatically sending scientific questions to Gemini.
2. Scientific computing
- SM21 scientific-engine connection point.
- Support for connecting your scientific and physics modules.
- Designed to extend into mathematics, astrophysics and quantum-related computing.
Important: The actual SM19 and SM21 engines are not fully integrated into this website package yet.
3. AI Media Lab
- AI image-generation interface.
- Video-generation request support.
- Pollinations integration.
4. Website interface
- Anjay AI branding.
- Dark technology-inspired design.
- Overview page.
- AI Workspace.
- Media Lab.
- Pricing section.
- Responsive layout for different screen sizes.
5. Backend and deployment
- Python FastAPI backend.
- API endpoints for chat, media and health checks.
- Environment-variable support for API keys.
- Render deployment support.
Project structure
File	Purpose
app/main.py	Backend
static/index.html	Website interface
reference/	Redacted original AI source
requirements.txt	Python dependencies
.env.example	API-key configuration
README.md	Setup instructions
