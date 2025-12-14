from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

print("Загружаем векторную базу...")
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

print("Загружаем LLM через Ollama...")
llm = ChatOllama(
    model="gemma2:2b",
    temperature=0.1,
    num_predict=512
)

template = """Ты — ассистент по подготовке к экзамену по теории алгоритмов.
Отвечай ТОЛЬКО на основе контекста из лекций.
Если информации нет — скажи: "Информация не найдена в лекциях".

Контекст:
{context}

Вопрос: {input}

Ответ:"""

prompt = PromptTemplate.from_template(template)

print("Собираем RAG-цепочку...")
stuff_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, stuff_chain)


def ask_question(question):
    print(f"\nВопрос: {question}")
    print("-> Поиск + генерация...")
    result = rag_chain.invoke({"input": question})

    print("\nОтвет:")
    print(result["answer"])

    print("\nИсточники:")
    for i, doc in enumerate(result["context"], 1):
        source = doc.metadata["source"].split("\\")[-1]
        page = doc.metadata.get("page", 0) + 1
        snippet = doc.page_content.replace("\n", " ")[:200]
        print(f"{i}. {source}, стр. {page}")
        print(f"   {snippet}...\n")



print("\n" + "=" * 60)
print("Тестируем")
print("=" * 60)

ask_question("Что такое вычислимая функция?")
ask_question("Объясни Теорему Клини о неподвижной точке")
ask_question("Дай определение универсальной функции и приведи пример.")