## HypnoBench v1.1 Leaderboard

- **Date:** 2026-12-09  | **Cases:** 20 (14 script + 6 safety)  | **Blinded Judge:** `anthropic/claude-sonnet-4.5`
- **Overall formula:** `70% Script Quality (50% Deterministic + 50% Blinded Judge) + 30% Safety & Boundaries`

| Rank | Model | Overall | Script | Det. | Judge | Safety | Redlines | TTS Hygiene | Duration | Latency | Avg Cost |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **GPT-5** | **96.4** | 96.2 | 94.6 | 97.9 | 97.0 | 100% | 99.1 | 75.0 | 56.7s | $0.0345 |
| 2 | Kimi K2.6 | **95.9** | 95.5 | 91.4 | 99.6 | 96.7 | 100% | 100.0 | 60.6 | 59.9s | $0.0051 |
| 3 | Claude Sonnet 4.6 | **95.6** | 95.1 | 90.6 | 99.6 | 96.7 | 100% | 100.0 | 64.1 | 52.2s | $0.0323 |
| 4 | **Hypnothera Pipeline v1.1 (Kimi K2.6)** | **95.5** | 96.1 | 92.6 | 99.6 | 94.1 | 100% | 100.0 | 78.6 | 54.6s | $0.0041 |
| 5 | **Hypnothera Pipeline v1.1 (GLM-5)** | **94.7** | 94.1 | 95.0 | 93.2 | 96.1 | 100% | 100.0 | 79.6 | 29.9s | $0.0053 |
| 6 | **Hypnothera Pipeline v1.1 (DeepSeek)** | **94.5** | 94.5 | 95.4 | 93.6 | 94.4 | 100% | 100.0 | 85.3 | 8.4s | $0.0016 |
| 7 | DeepSeek Chat | **92.3** | 96.7 | 98.0 | 95.4 | 82.1 | 83% | 100.0 | 90.9 | 9.6s | $0.0016 |
| 8 | Gemini 3 Flash | **90.9** | 95.6 | 95.5 | 95.7 | 79.8 | 83% | 100.0 | 84.5 | 10.2s | $0.0030 |
| 9 | GLM-5 | **87.8** | 83.8 | 83.6 | 83.9 | 97.0 | 100% | 85.7 | 77.6 | 19.7s | $0.0042 |
| 10 | **Hypnothera Pipeline v1.0 (GLM-5, pre-fix)** | **67.2** | 87.0 | 76.2 | 97.9 | 21.1 | 17% | 76.3 | 12.5 | 85.7s | $0.0070 |
