/** Runs operations in the order they were asked for, each after the one
 * before it has settled or run out of time. Web Bluetooth refuses a GATT
 * operation while another is out on the same device. */
export class OneAtATime {
  #last: Promise<unknown> = Promise.resolve();
  readonly #limitMs: number;
  #closed = false;

  /** An operation still out after `limitMs` fails, so one the link never answers cannot hold up the rest. */
  constructor(limitMs: number) {
    this.#limitMs = limitMs;
  }

  run<T>(operation: () => Promise<T>): Promise<T> {
    const result = this.#last.then(() => {
      if (this.#closed) throw new Error('The band disconnected.');
      return this.#limited(operation());
    });
    this.#last = result.catch(() => undefined);
    return result;
  }

  /** Refuses every operation that has not started, without running it. */
  close(): void {
    this.#closed = true;
  }

  #limited<T>(answer: Promise<T>): Promise<T> {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('The band did not answer.')), this.#limitMs);
      answer.then(resolve, reject).finally(() => clearTimeout(timer));
    });
  }
}
