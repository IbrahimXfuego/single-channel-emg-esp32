# Study model verification

The [v1.0.0 release](https://github.com/IbrahimXfuego/single-channel-emg-esp32/releases/tag/v1.0.0) provides both ESP32 inference files. Verify the extracted files against these SHA-256 digests. The original Python checkpoint remains private and is listed for provenance. A training run on synthetic inputs will produce different values.

| File | SHA-256 |
| --- | --- |
| candidate.joblib | 6d3b038969f2a5924a6209948e8aa6345e1e2e6ce863c3b54addfd8a45791c19 |
| vote600.bin | e56b255f779e0dc10c5cf86d6586ca9e8cd06ff2757b99ac37c0516b689573b9 |
| vote600.hpp (Windows CRLF) | 2386439568f16560c26a7db1b4724784d71d6eba31c89afbece0b901829c3401 |
| vote600.hpp (LF) | d5ffe6b081e10985514e8327a355b98c4becea8c98ca48472cbb4065ed391f72 |

The original exporter hashed header text with LF before Windows wrote CRLF line endings. Both digests above were checked against the archived header. The binary digests use the exact bytes on disk.
