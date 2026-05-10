import faiss
import numpy as np


class VectorStore:

    def __init__(self):

        self.index = None
        self.chunks = []


    def create_index(self, embeddings, chunks):

        dimension = len(embeddings[0])

        self.index = faiss.IndexFlatL2(dimension)

        embedding_array = np.array(
            embeddings,
            dtype="float32"
        )

        self.index.add(embedding_array)

        self.chunks = chunks


    def search(self, query_embedding, top_k=3):

        query_array = np.array(
            [query_embedding],
            dtype="float32"
        )

        distances, indices = self.index.search(
            query_array,
            top_k
        )

        results = []

        for i, idx in enumerate(indices[0]):

            distance = distances[0][i]

            if distance < 1.5:

                results.append(self.chunks[idx])

        return results