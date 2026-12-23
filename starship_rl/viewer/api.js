// Talks to the small Python server behind this page.

/** Fetch an address such as 'runs'. Problems come back as an Error whose message people can read. */
export async function ask(address) {
  let response;
  try {
    response = await fetch(`api/${address}`);
  } catch { // no answer at all
    throw new Error('Python has stopped, so this page can no longer load flights. '
      + 'To carry on, run: starship watch');
  }
  if (response.ok) return response;
  const { error } = await response.json().catch(() => ({ error: `Error ${response.status}` }));
  throw new Error(error);
}

export async function askJson(address) {
  return (await ask(address)).json();
}
