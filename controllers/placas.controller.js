const Placa = require("../models/Placas");

const verificarPlacas = async (req, res) => {
  try {
    const { placas } = req.body;

    if (!Array.isArray(placas) || placas.length === 0)
      return res
        .status(400)
        .json({ message: "Debes enviar un array de placas." });

    // Busca en la BD las placas que existan dentro del array
    const placasEncontradas = await Placa.find({
      placa: { $in: placas },
    }).lean();

    if (placasEncontradas.length === 0) return res.status(204).send(); // No Content

    // Devuelve solo las placas que sí existen
    const resultado = placasEncontradas.map((p) => p.placa);
    return res.status(200).json({ existentes: resultado });
  } catch (error) {
    console.error("Error verificando placas:", error.message);
    return res.status(500).json({ message: "Error en el servidor" });
  }
};

module.exports = { verificarPlacas };
