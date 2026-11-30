import "./styles/index.css";
import { startApp } from "./app.ts";
import { errorMessage } from "./ui/dom.ts";

try {
  startApp();
} catch (error) {
  const main = document.getElementById("main");
  if (main) {
    main.textContent = `Failed to start the visualizer: ${errorMessage(error)}`;
  }
  console.error(error);
}
