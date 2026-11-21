/** Original voice inputs, kept in this browser so server references can be recreated after a restart. */
export interface SavedVoice {
  name: string;
  wav: Blob;
  transcript: string;
  seconds: number;
  peaks: Float32Array;
  updatedAt: number;
}

let database: Promise<IDBDatabase> | null = null;

function openDatabase(): Promise<IDBDatabase> {
  if (database) return database;
  database = new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open("drama-voices", 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("voices", { keyPath: "name" });
    };
    request.onerror = () => reject(request.error ?? new Error("Could not open the voice library."));
    request.onblocked = () => reject(new Error("Close other Drama tabs to update the voice library."));
    request.onsuccess = () => {
      const db = request.result;
      db.onversionchange = () => {
        db.close();
        database = null;
      };
      resolve(db);
    };
  }).catch((error) => {
    database = null;
    throw error;
  });
  return database;
}

async function transaction<T>(mode: IDBTransactionMode, operation: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await openDatabase();
  return new Promise<T>((resolve, reject) => {
    const tx = db.transaction("voices", mode);
    const request = operation(tx.objectStore("voices"));
    let result!: T;
    request.onsuccess = () => { result = request.result; };
    tx.oncomplete = () => resolve(result);
    tx.onerror = () => reject(tx.error ?? request.error ?? new Error("Could not update the voice library."));
    tx.onabort = () => reject(tx.error ?? new Error("Voice library update was cancelled."));
  });
}

export async function savedVoices(): Promise<SavedVoice[]> {
  const voices = await transaction<SavedVoice[]>("readonly", (store) => store.getAll());
  return voices.sort((a, b) => a.name.localeCompare(b.name));
}

export async function saveVoice(voice: SavedVoice): Promise<void> {
  await transaction("readwrite", (store) => store.put(voice));
}

export async function forgetVoice(name: string): Promise<void> {
  await transaction("readwrite", (store) => store.delete(name));
}
