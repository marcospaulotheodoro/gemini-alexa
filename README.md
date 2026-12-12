# Alexa Theodoro's

Skill pessoal de inteligência artificial para a Alexa (Amazon Echo Dot), que responde perguntas em linguagem natural usando o Google Gemini, sem precisar de assinatura Prime nem de API paga.

## O que é

De fábrica, a Alexa responde bem a comandos simples (tocar música, previsão do tempo, timer), mas trava em perguntas abertas. Este projeto dá a ela um "cérebro" próprio: uma skill hospedada na nuvem que recebe a pergunta, consulta o Gemini e devolve a resposta pela voz da Alexa, em português.

Ativação por voz: **"Alexa, ativar Theodoro"** dispara a rotina **"abrir modo inteligente"**, que entra no modo de conversa com a IA.

## Como funciona

1. Falo com o Echo Dot (5ª geração).
2. A Alexa envia o texto da pergunta para a skill.
3. A skill (código hospedado na Vercel, na camada gratuita) encaminha a pergunta ao Google Gemini.
4. A resposta volta e a Alexa fala em português.

## Objetivo

Transformar a Alexa num assistente pessoal útil para o dia a dia, com foco em:

- Notícias do dia (tecnologia, cibersegurança, mercado e investimentos)
- Futebol (Corinthians)
- Perguntas gerais respondidas por IA

## Stack

- Node.js / TypeScript
- Alexa Skills Kit (ASK)
- Google Gemini (camada gratuita)
- Hospedagem na Vercel

## Status

Em desenvolvimento. A skill já responde no simulador da Amazon e pela rotina de voz. Próximos passos: permitir perguntas em sequência (continuar a conversa a partir da resposta anterior) e trazer um resumo das notícias do dia.

## Créditos

Projeto baseado no repositório original [gemini-alexa](https://github.com/Dleffe/gemini-alexa), adaptado para uso pessoal.
