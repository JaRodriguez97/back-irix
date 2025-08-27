const express = require("express");
const cors = require("cors");
const morgan = require("morgan");
require("dotenv").config();
const { connectDB } = require("./database");

const placasRoutes = require("./routes/placas.routes");

const app = express();

// Conexión DB
connectDB();

// Middlewares básicos
app.use(cors());
app.use(morgan("dev"));
app.use(express.json());

// Rutas
app.use("/api/placas", placasRoutes);

// Puerto
const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`Servidor corriendo en http://localhost:${PORT}`);
});
