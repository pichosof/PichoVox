# ADR 003 — Privacidade e controle local

Decisão implementada na CLI e na inferência.

- A instalação acessa fornecedores de pacotes e modelos. O processo de inferência usa arquivos já verificados, define os modos offline do Hugging Face e bloqueia operações de rede do Python. Essa proteção tem o escopo do processo de inferência.
- A tradução ao vivo trata o áudio em memória. O histórico estatístico é temporário por direção. Silenciar limpa resultados pendentes e as previsões. Uma falha de dispositivo encerra a sessão sem ativar o repasse da fala original.
- O teste `route` exige `--bypass` explícito para encaminhar o áudio original. Os testes `probe` e `probe-isolation` usam sinais sintéticos. A opção `-Check` carrega e prepara as rotas sem iniciar a captura.
- A saída de `diagnose` contém nomes e identificadores de dispositivos. O resumo da sessão contém métricas. As legendas são opcionais. Os argumentos de vocabulário podem permanecer no histórico do shell.
- A tradução por arquivo imprime texto e salva o WAV solicitado. Ferramentas de benchmark gravam amostras e relatórios locais. Revise o conteúdo antes de compartilhar logs, capturas de tela ou saídas de terminal.
