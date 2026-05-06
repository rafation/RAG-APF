export function parseCommand(input: string) {
  if (!input.startsWith("/")) return null;

  const [command, ...rest] = input.slice(1).split(" ");

  return {
    skill: command,
    args: rest.join(" "),
  };
}
