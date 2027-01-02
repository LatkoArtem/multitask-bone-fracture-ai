// One job at a time: two answers at once would only slow each other down. A job whose turn comes when nobody waits for it
// any more is skipped and gives null.
export function queue(work) {
  let last = Promise.resolve()
  return (wanted, ...job) => {
    const mine = last.then(() => (wanted() ? work(...job) : null))
    last = mine.catch(() => {})
    return mine
  }
}
