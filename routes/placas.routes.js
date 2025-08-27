const { Router } = require("express");
const { verificarPlacas } = require("../controllers/placas.controller");

const router = Router();

// Endpoint POST /api/placas/verificar
router.post("/verificar", verificarPlacas);

module.exports = router;
