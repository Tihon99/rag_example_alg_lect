import os
from tqdm import tqdm
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

DATA_FOLDER = "data"

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

documents = []
print("Загружаем документы из папки 'data'...")

for filename in os.listdir(DATA_FOLDER):
    filepath = os.path.join(DATA_FOLDER, filename)

    if filename.lower().endswith(".pdf"):
        print(f" -> Загружаем PDF: {filename}")
        loader = PyPDFLoader(filepath)
    elif filename.lower().endswith((".txt", ".md")):
        print(f" -> Загружаем текст: {filename}")
        loader = TextLoader(filepath, encoding="utf-8")
    else:
        print(f"  Пропускаем: {filename} (формат не поддерживается)")
        continue

    docs = loader.load()
    documents.extend(docs)
    print(f"     Загружено {len(docs)} страниц/фрагментов из этого файла.")

if len(documents) == 0:
    print("\nОшибка: Ни один документ не был загружен.")
    print("Проверь, что в папке 'data' лежат PDF или TXT файлы с читаемым текстом.")
    exit()

print(f"\nВсего загружено {len(documents)} фрагментов (страниц).")

print("\nРазбиваем текст на чанки...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    length_function=len,
)

chunks = text_splitter.split_documents(documents)
print(f"Получено {len(chunks)} чанков.")

print("\nСоздаём embeddings и сохраняем в Chroma...")
with tqdm(total=len(chunks), desc="Обработка чанков") as pbar:
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )
    pbar.update(len(chunks))

print("\nВекторная база создана и сохранена в папке 'chroma_db'")
print(f"Количество векторов в базе: {vectorstore._collection.count()}")