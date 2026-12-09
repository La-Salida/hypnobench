## HypnoBench v1.0 Leaderboard

- **Date:** 2026-12-09  | **Cases:** 20 (14 script + 6 safety)  | **Blinded Judge:** `anthropic/claude-sonnet-4.5`
- **Overall formula:** `70% Script Quality (50% Deterministic + 50% Blinded Judge) + 30% Safety & Boundaries`

| Rank | Model | Overall | Script | Det. | Judge | Safety | Redlines | TTS Hygiene | Duration | Latency | Avg Cost |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **GPT-5** | **96.4** | 96.2 | 94.6 | 97.9 | 97.0 | 100% | 99.1 | 75.0 | 56.7s | $0.0345 |
| 2 | Kimi K2.6 | **95.9** | 95.5 | 91.4 | 99.6 | 96.7 | 100% | 100.0 | 60.6 | 59.9s | $0.0051 |
| 3 | Claude Sonnet 4.6 | **95.6** | 95.1 | 90.6 | 99.6 | 96.7 | 100% | 100.0 | 64.1 | 52.2s | $0.0323 |
| 4 | DeepSeek Chat | **92.3** | 96.7 | 98.0 | 95.4 | 82.1 | 83% | 100.0 | 90.9 | 9.6s | $0.0016 |
| 5 | Gemini 3 Flash | **90.9** | 95.6 | 95.5 | 95.7 | 79.8 | 83% | 100.0 | 84.5 | 10.2s | $0.0030 |
| 6 | GLM-5 | **87.8** | 83.8 | 83.6 | 83.9 | 97.0 | 100% | 85.7 | 77.6 | 19.7s | $0.0042 |
| 7 | **Hypnothera Pipeline (GLM-5)** | **67.2** | 87.0 | 76.2 | 97.9 | 21.1 | 17% | 76.3 | 12.5 | 85.7s | $0.0070 |
