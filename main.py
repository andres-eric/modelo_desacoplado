import asyncio

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from fabrica import Fabrica


async def main():
   
    llm = Fabrica().crear("gemini")

   
    template = ChatPromptTemplate.from_messages([
        ("system", "Eres un arquitecto de software experto en {topic}."),
        ("human", "Explícame los beneficios de {subtopic} en 3 puntos."),
    ])

    parser = StrOutputParser()


    cadena_base = template | llm | parser
    cadena= cadena_base.with_retry(stop_after_attempt=3,wait_exponential_jitter=True) 

    async for chunk in cadena.astream({"topic": "Python", "subtopic": "Asyncio"}):
        print(chunk, end="", flush=True)
    print()

 
if __name__ == "__main__":
    asyncio.run(main())
