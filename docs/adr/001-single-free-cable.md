# ADR 001 — Um cabo virtual gratuito

Decisão implementada para o laboratório.

O [VB-CABLE gratuito](https://vb-audio.com/Cable/) oferece um percurso de áudio. A aplicação envia a fala em inglês a `CABLE Input` e a videoconferência lê `CABLE Output` como microfone. `CABLE In 16ch` pertence ao mesmo cabo e o uso simultâneo para a outra direção provoca mistura de áudio.

A segunda rota usa WASAPI loopback em uma saída de reprodução independente, como HDMI com o som acústico desativado ou um dispositivo virtual que já esteja instalado. Essa saída recebe apenas a conferência. O áudio traduzido em português vai para o headset. A aplicação recusa o loopback de uma saída padrão de mídia ou comunicação.

O teste `probe-isolation` verifica as duas rotas separadas e simultâneas. O usuário ainda precisa conferir as seleções do aplicativo de reunião. Sem uma segunda saída isolada, é possível operar [somente o envio](../../README.md#uma-direcao).
