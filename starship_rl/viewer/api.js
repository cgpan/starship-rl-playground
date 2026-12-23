// Talks to the small Python server behind this page.

/** The server gave no answer at all, so Python has probably been closed. */
export class Disconnected extends Error {}

/** Fetch an address such as 'runs'. Problems come back as an Error whose message people can read. */
export async function ask(address) {
  let response;
  try {
    response = await fetch(`api/${address}`);
  } catch {
    throw new Disconnected('Python has stopped, so this page can no longer load flights. '
      + 'To carry on, run: starship watch');
  }
  if (response.ok) return response;
  const { error } = await response.json().catch(() => ({ error: `Error ${response.status}` }));
  throw new Error(error);
}

export async function askJson(address) {
  return (await ask(address)).json();
}
